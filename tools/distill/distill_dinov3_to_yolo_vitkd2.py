#!/usr/bin/env python3
"""
distill_dinov3_to_yolo_vitkd.py

ViTKD-like adapted distillation: DINOv3 (ViT) teacher -> YOLO backbone student
Features:
 - multi-layer hooks: shallow mimic + deep masked generation
 - shallow loss: normalized MSE + cosine similarity term
 - deep loss: conv-based masked generator; compute loss only on masked positions
 - saves student state_dict and optional proj/generator params

Author: ChatGPT (adapted for your use-case)
"""
import argparse
import os
import csv
import time
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ---------------- Dataset ----------------
class UnlabeledImageFolder(Dataset):
    def __init__(self, root, transform=None):
        self.paths = []
        for d, _, files in os.walk(root):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tif')):
                    self.paths.append(os.path.join(d, f))
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

# ---------------- Hook helper ----------------
# 替换原来的 register_hook 实现为下面这个更稳健的版本
def register_hook(module, feat_dict, name):
    import torch

    def extract_tensor(x):
        """递归查找 x 中的第一个 torch.Tensor 并返回它（未改变设备/dtype），找不到则返回 None。"""
        if isinstance(x, torch.Tensor):
            return x
        if isinstance(x, (list, tuple)):
            for el in x:
                t = extract_tensor(el)
                if t is not None:
                    return t
        if isinstance(x, dict):
            for v in x.values():
                t = extract_tensor(v)
                if t is not None:
                    return t
        return None

    def hook(module, inp, output):
        # 尝试提取 tensor
        t = extract_tensor(output)
        if t is None:
            # 如果没找到 tensor，给出清晰的提示（包含 output 的类型，用于调试）
            raise RuntimeError(f"[Hook Error] hook for '{name}' could not find a torch.Tensor in output; output type: {type(output)}")
        # 存入 feat_dict（detach 避免占用计算图）
        feat_dict[name] = t.detach()

    return module.register_forward_hook(hook)


# ---------------- Masked Generator ----------------
class MaskedGenerator(nn.Module):
    """
    A small conv-based generator that takes student feature maps with masked tokens
    and attempts to reconstruct teacher deep features.
    """
    def __init__(self, in_ch, out_ch, mid_ch=None):
        super().__init__()
        if mid_ch is None:
            mid_ch = max(64, in_ch)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=True),
        )
        # learnable mask token per channel of student
        self.register_parameter("mask_token", nn.Parameter(torch.randn(1, in_ch, 1, 1)))

    def forward(self, feat, mask):
        # feat: (B, C, H, W)
        # mask: (B, 1, H, W) values 0/1 indicating masked positions
        token = self.mask_token.expand(feat.size(0), -1, feat.size(2), feat.size(3))
        feat_masked = feat * (1.0 - mask) + token * mask
        return self.conv(feat_masked)

# ---------------- Train loop (with CSV logging) ----------------
def train_distill(
    teacher,
    student,
    dataloader,
    device,
    teacher_feats,
    student_feats,
    shallow_name="t_shallow",
    deep_name="t_deep",
    s_shallow_name="s_shallow",
    s_deep_name="s_deep",
    epochs=50,
    student_lr=1e-4,
    proj_lr=1e-3,
    weight_decay=1e-4,
    mask_ratio=0.5,
    alpha=1.0,   # shallow weight
    beta=0.3,    # deep weight
    log_path: str = None,
):
    teacher.eval()
    student.train()

    # freeze teacher params (no grads)
    for p in teacher.parameters():
        p.requires_grad = False

    # prepare projectors / generators placeholders (instantiated on first batch)
    student_proj = None   # for shallow channel mapping if needed
    student_gen = None    # masked generator for deep

    # build optimizer (start with student params)
    optimizer = optim.AdamW(student.parameters(), lr=student_lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # logging
    csv_file = None
    csv_writer = None
    global_step = 0
    if log_path is not None:
        log_path = Path(log_path)
        first_write = not log_path.exists()
        csv_file = open(log_path, "a", newline="")
        csv_writer = csv.writer(csv_file)
        if first_write:
            csv_writer.writerow(["epoch", "iter", "global_step", "loss", "shallow_mse", "shallow_cos", "deep_mse_masked", "timestamp"])

    try:
        for epoch in range(epochs):
            total_loss = 0.0
            n_images = 0

            sum_shallow_mse = 0.0
            sum_shallow_cos = 0.0
            sum_deep_mse = 0.0
            deep_count = 0

            for it, imgs in enumerate(dataloader):
                imgs = imgs.to(device)

                # forward teacher (frozen)
                with torch.no_grad():
                    _ = teacher(imgs)

                # forward student (hooks fill student_feats)
                _ = student(imgs)

                t_shallow = teacher_feats.get(shallow_name, None)
                t_deep = teacher_feats.get(deep_name, None)
                s_shallow = student_feats.get(s_shallow_name, None)
                s_deep = student_feats.get(s_deep_name, None)
                if t_shallow is None or t_deep is None or s_shallow is None or s_deep is None:
                    raise RuntimeError("One of required features is None - check hook registration and that hooks fired.")

                # normalize shapes: teacher may output (B, N, C)
                # ---------- 更稳健的 to_spatial + 使用（替换原有实现） ----------
                import math
                import torch.nn.functional as F  # 确保 F 在作用域中

                def to_spatial(tensor, target_hw=None):
                    """
                    把 tensor (B,N,C) 或 (B,C,H,W) 统一为 (B,C,H,W).
                    如果 tensor.dim()==3 (B,N,C)，会尝试以下策略（按顺序）:
                      1) 尝试去掉 0/1/2 个开头 token（如 cls/distill），检查剩余是否为完全平方 -> reshape
                      2) 如果提供 target_hw=(Ht,Wt)，尝试 k=0/1/2 去除 token 后看 (N-k)==Ht*Wt -> reshape
                      3) 如果提供 target_hw，fallback：把 (B,N,C) -> (B,C,1,N) 并用 bilinear 插值到 (Ht,Wt)
                      4) 否则抛错（包含详细信息）
                    """
                    if tensor.dim() == 4:
                        return tensor
                    if tensor.dim() == 3:
                        B, N, C = tensor.shape
                        # 1) 尝试移除 0/1/2 个开头 token，使剩余为 perfect square
                        for k in (0, 1, 2):
                            M = N - k
                            if M <= 0:
                                continue
                            s = int(math.isqrt(M))
                            if s * s == M:
                                if k == 0:
                                    return tensor.transpose(1, 2).reshape(B, C, s, s)
                                else:
                                    return tensor[:, k:, :].transpose(1, 2).reshape(B, C, s, s)

                        # 2) 如果目标空间大小已知，尝试匹配 target_hw (remove 0/1/2 then (N-k)==Ht*Wt)
                        if target_hw is not None:
                            Ht, Wt = target_hw
                            for k in (0, 1, 2):
                                M = N - k
                                if M == Ht * Wt:
                                    if k == 0:
                                        return tensor.transpose(1, 2).reshape(B, C, Ht, Wt)
                                    else:
                                        return tensor[:, k:, :].transpose(1, 2).reshape(B, C, Ht, Wt)

                            # 3) fallback: treat sequence as 1 x N image and bilinearly interpolate to (Ht,Wt)
                            #    转为 (B, C, 1, N) 再插值到 (Ht, Wt)
                            t = tensor.transpose(1, 2).reshape(B, C, 1, N)
                            try:
                                t_up = F.interpolate(t, size=(Ht, Wt), mode='bilinear', align_corners=False)
                                return t_up
                            except Exception as e:
                                raise RuntimeError(
                                    f"[to_spatial fallback error] failed to interpolate (B,C,1,N)->(B,C,{Ht},{Wt}). "
                                    f"Original (B,N,C)=({B},{N},{C}). Exception: {e}"
                                )

                        # 4) 若没有 target_hw，则无法继续
                        raise RuntimeError(
                            f"[to_spatial error] cannot reshape tensor with shape (B={B}, N={N}, C={C}). "
                            "Tried removing 0/1/2 head tokens but (N-k) is not a perfect square, "
                            "and no target_hw was provided for interpolation fallback."
                        )
                    raise RuntimeError(f"[to_spatial error] unexpected tensor.dim()={tensor.dim()}")

                # ------------ 在 train_distill 中，将原先对 t_shallow,t_deep,s_shallow,s_deep 的处理替换为下面逻辑 ------------
                # (把下面这段替换你脚本中相应的位置——即取得 teacher_feats/student_feats 后的处理部分)

                # 假定 teacher_feats 包含 key shallow_name, deep_name； student_feats 包含 s_shallow_name, s_deep_name
                t_shallow = teacher_feats.get(shallow_name, None)
                t_deep = teacher_feats.get(deep_name, None)
                s_shallow = student_feats.get(s_shallow_name, None)
                s_deep = student_feats.get(s_deep_name, None)
                if t_shallow is None or t_deep is None or s_shallow is None or s_deep is None:
                    raise RuntimeError(
                        "t_shallow/t_deep/s_shallow/s_deep one of them is None - check hook registration and that hooks fired.")

                # 先把 student features 统一成 (B,C,H,W) — 这些通常已经是 4D，但做统一转换更稳健
                s_shallow = to_spatial(s_shallow)
                s_deep = to_spatial(s_deep)

                # 然后把 teacher features 尝试转换为与 student 对齐的空间大小（优先匹配 student 的空间）
                t_shallow = to_spatial(t_shallow, target_hw=s_shallow.shape[-2:])
                t_deep = to_spatial(t_deep, target_hw=s_deep.shape[-2:])

                # 最后把它们搬到 device
                t_shallow = t_shallow.to(device)
                t_deep = t_deep.to(device)
                s_shallow = s_shallow.to(device)
                s_deep = s_deep.to(device)

                # create student_proj if channel mismatch in shallow
                if student_proj is None:
                    in_ch = s_shallow.shape[1]
                    out_ch = t_shallow.shape[1]
                    if in_ch != out_ch:
                        mid_ch = max(64, out_ch // 2, in_ch // 4)
                        student_proj = nn.Sequential(
                            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
                            nn.BatchNorm2d(mid_ch),
                            nn.SiLU(inplace=True),
                            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=True),
                        ).to(device)
                        # init
                        for m in student_proj.modules():
                            if isinstance(m, nn.Conv2d):
                                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                                if m.bias is not None:
                                    nn.init.zeros_(m.bias)
                            elif isinstance(m, nn.BatchNorm2d):
                                nn.init.ones_(m.weight)
                                nn.init.zeros_(m.bias)
                        optimizer.add_param_group({'params': student_proj.parameters(), 'lr': proj_lr, 'weight_decay': weight_decay})
                        print(f"[Info] Created student_proj (shallow): {in_ch} -> {mid_ch} -> {out_ch}. proj_lr={proj_lr}")
                    else:
                        print(f"[Info] No shallow channel mismatch: student channels {in_ch}, teacher channels {out_ch}. No proj created.")

                # handle spatial mismatch for shallow (interpolate teacher -> student spatial size)
                if t_shallow.shape[-2:] != s_shallow.shape[-2:]:
                    t_shallow = F.interpolate(t_shallow, size=s_shallow.shape[-2:], mode="bilinear", align_corners=False)

                # apply shallow projection if present
                if student_proj is not None:
                    s_shallow_mapped = student_proj(s_shallow)
                else:
                    s_shallow_mapped = s_shallow

                # shallow normalize & mimic losses
                t_sh_n = F.normalize(t_shallow, dim=1)
                s_sh_n = F.normalize(s_shallow_mapped, dim=1)
                mse_shallow = F.mse_loss(s_sh_n, t_sh_n)
                # cosine similarity term: mean of per-pixel cosine over (B,H,W)
                with torch.no_grad():
                    cos_map = (s_sh_n * t_sh_n).sum(dim=1)  # (B,H,W)
                cos_mean = float(cos_map.mean().item())
                cos_loss = 1.0 - cos_mean  # encourage high cosine

                shallow_loss = mse_shallow + 0.5 * cos_loss  # weight for cos term adjustable

                # ---------------- deep masked generation ----------------
                # create student_gen if needed
                if student_gen is None:
                    in_ch = s_deep.shape[1]
                    out_ch = t_deep.shape[1]
                    student_gen = MaskedGenerator(in_ch=in_ch, out_ch=out_ch).to(device)
                    optimizer.add_param_group({'params': student_gen.parameters(), 'lr': proj_lr, 'weight_decay': weight_decay})
                    print(f"[Info] Created student_gen (deep): {in_ch} -> ... -> {out_ch}. proj_lr={proj_lr}")

                # spatial align deep teacher to student deep
                if t_deep.shape[-2:] != s_deep.shape[-2:]:
                    t_deep = F.interpolate(t_deep, size=s_deep.shape[-2:], mode="bilinear", align_corners=False)

                B, C, H, W = s_deep.shape
                # create random mask per sample (same shape)
                # mask: float tensor 0/1 with shape (B,1,H,W)
                mask = (torch.rand(B, 1, H, W, device=device) < mask_ratio).float()

                s_gen = student_gen(s_deep, mask)  # (B, out_ch, H, W)
                # compute deep loss only on masked positions
                # create boolean mask expand to channels
                mask_bool = mask.bool().expand(-1, s_gen.shape[1], -1, -1)
                if mask_bool.sum() > 0:
                    t_sel = t_deep[mask_bool]
                    s_sel = s_gen[mask_bool]
                    deep_mse_masked = F.mse_loss(s_sel, t_sel)
                else:
                    deep_mse_masked = torch.tensor(0.0, device=device)

                # final combined loss
                loss = alpha * shallow_loss + beta * deep_mse_masked

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # logging values
                shallow_mse_val = float(mse_shallow.item())
                shallow_cos_val = cos_mean
                deep_mse_val = float(deep_mse_masked.item() if isinstance(deep_mse_masked, torch.Tensor) else deep_mse_masked)

                # write CSV row
                if csv_writer is not None:
                    global_step += 1
                    ts = time.time()
                    csv_writer.writerow([epoch + 1, it + 1, global_step, float(loss.item()), shallow_mse_val, shallow_cos_val, deep_mse_val, ts])
                    if global_step % 20 == 0:
                        csv_file.flush()

                total_loss += float(loss.item()) * imgs.size(0)
                n_images += imgs.size(0)
                sum_shallow_mse += shallow_mse_val * imgs.size(0)
                sum_shallow_cos += shallow_cos_val * imgs.size(0)
                sum_deep_mse += deep_mse_val * imgs.size(0)
                deep_count += imgs.numel()

            epoch_loss = total_loss / max(1, n_images)
            epoch_shallow_mse = sum_shallow_mse / max(1, n_images)
            epoch_shallow_cos = sum_shallow_cos / max(1, n_images)
            epoch_deep_mse = sum_deep_mse / max(1, n_images) if n_images > 0 else float("nan")
            print(f"[Epoch {epoch+1}] avg_loss={epoch_loss:.6f}  shallow_mse={epoch_shallow_mse:.6f}  shallow_cos={epoch_shallow_cos:.4f}  deep_mse_masked={epoch_deep_mse:.6f}")

            try:
                scheduler.step()
            except Exception:
                pass

    finally:
        if csv_file is not None:
            csv_file.close()

    # return created modules (could be None)
    return student_proj, student_gen

# ---------------- Utilities to pick modules for hooks ----------------
def find_teacher_layers(teacher):
    """
    Try to find sensible shallow and deep modules in the teacher (DINOv3 ViT).
    Returns (shallow_module, deep_module, shallow_name, deep_name)
    """
    shallow = getattr(teacher, "patch_embed", None)
    shallow_name = "t_shallow"
    deep = None
    deep_name = "t_deep"
    # common ViT layout: teacher.blocks is a ModuleList
    for attr in ("blocks", "encoder", "layers"):
        if hasattr(teacher, attr):
            container = getattr(teacher, attr)
            try:
                # try last block or last layer
                candidate = container[-1]
                deep = candidate
                break
            except Exception:
                continue
    if deep is None:
        deep = teacher  # fallback whole model
        print("[Warn] Could not find teacher.blocks[-1], using teacher as deep hook.")
    if shallow is None:
        shallow = teacher  # fallback
        print("[Warn] Could not find teacher.patch_embed, using teacher as shallow hook.")
    return shallow, deep, shallow_name, deep_name

def find_student_layers(student):
    """
    Try to find reasonable shallow/deep feature-producing modules in YOLO student.
    We'll try student.model list: choose an early conv/block for shallow, a later stage for deep.
    Returns (s_shallow_module, s_deep_module, s_shallow_name, s_deep_name)
    """
    s_shallow_name = "s_shallow"
    s_deep_name = "s_deep"
    s_shallow = None
    s_deep = None
    # ultralytics YOLO model often has .model (nn.ModuleList)
    try:
        model_list = student.model  # if student is YOLO.model (Detect net) this typically works
        # choose indices that usually correspond to early/late features; these are heuristics
        idx_shallow = min(4, len(model_list)-1)
        idx_deep = min(10, len(model_list)-1)
        s_shallow = model_list[idx_shallow]
        s_deep = model_list[idx_deep]
    except Exception:
        # fallback to student itself
        s_shallow = student
        s_deep = student
        print("[Warn] Could not access student.model[...] - using student as both shallow & deep hook.")
    return s_shallow, s_deep, s_shallow_name, s_deep_name

# ---------------- Main ----------------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Info] Using device: {device}")

    # ========= 1. Load DINOv3 teacher =========
    from omegaconf import OmegaConf
    from dinov3.models import build_model_for_eval

    print("[Info] Loading DINOv3 teacher...")
    cfg = OmegaConf.load(args.dino_cfg)
    teacher = build_model_for_eval(cfg, args.teacher_ckpt, shard_unsharded_model=False)
    teacher = teacher.to(device)
    teacher.eval()
    print("[Info] Teacher loaded.")

    # ========= 2. Load YOLO student =========
    from ultralytics import YOLO
    print("[Info] Loading YOLO student...")
    y = YOLO(args.yolo_ckpt)
    student = y.model.to(device)
    print("[Info] Student loaded.")

    # ========= 3. Choose hook layers =========
    teacher_shallow_mod, teacher_deep_mod, t_sh_name, t_de_name = find_teacher_layers(teacher)
    student_shallow_mod, student_deep_mod, s_sh_name, s_de_name = find_student_layers(student)

    print("Using teacher shallow hook:", teacher_shallow_mod)
    print("Using teacher deep hook:", teacher_deep_mod)
    print("Using student shallow hook:", student_shallow_mod)
    print("Using student deep hook:", student_deep_mod)

    teacher_feats = {}
    student_feats = {}

    h_t_sh = register_hook(teacher_shallow_mod, teacher_feats, t_sh_name)
    h_t_de = register_hook(teacher_deep_mod, teacher_feats, t_de_name)
    h_s_sh = register_hook(student_shallow_mod, student_feats, s_sh_name)
    h_s_de = register_hook(student_deep_mod, student_feats, s_de_name)

    # ========= Data transforms & loader =========
    transform = transforms.Compose([
        transforms.RandomResizedCrop(512, scale=(0.4, 1.0)),  # give range for small objects
        transforms.RandomHorizontalFlip(0.5),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
    ])

    dataset = UnlabeledImageFolder(args.unlabeled_root, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(8, os.cpu_count() or 4),
        pin_memory=True,
    )

    # ========= Train =========
    student_proj, student_gen = train_distill(
        teacher=teacher,
        student=student,
        dataloader=loader,
        device=device,
        teacher_feats=teacher_feats,
        student_feats=student_feats,
        shallow_name=t_sh_name,
        deep_name=t_de_name,
        s_shallow_name=s_sh_name,
        s_deep_name=s_de_name,
        epochs=args.epochs,
        student_lr=args.student_lr,
        proj_lr=args.proj_lr,
        weight_decay=args.weight_decay,
        mask_ratio=args.mask_ratio,
        alpha=args.alpha,
        beta=args.beta,
        log_path=args.log,
    )

    # remove hooks
    h_t_sh.remove()
    h_t_de.remove()
    h_s_sh.remove()
    h_s_de.remove()

    # ========= Save =========
    out_path = Path(args.out)
    out_path_parent = out_path.parent
    out_path_parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": student.state_dict()}, str(out_path))
    print("Saved distilled backbone to:", str(out_path))

    if student_proj is not None:
        proj_path = str(out_path.with_suffix(".proj.pth"))
        torch.save({"proj": student_proj.state_dict()}, proj_path)
        print("Saved student_proj to:", proj_path)
    if student_gen is not None:
        gen_path = str(out_path.with_suffix(".gen.pth"))
        torch.save({"gen": student_gen.state_dict()}, gen_path)
        print("Saved student_gen to:", gen_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_ckpt", type=str, required=True)
    parser.add_argument("--dino_cfg", type=str, required=True)
    parser.add_argument("--yolo_ckpt", type=str, default="yolo11s.pt")
    parser.add_argument("--unlabeled_root", type=str, required=True)
    parser.add_argument("--out", type=str, default="yolo_backbone_distilled_vitkd.pth")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--student_lr", type=float, default=1e-4)
    parser.add_argument("--proj_lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--mask_ratio", type=float, default=0.5, help="mask ratio for deep generation")
    parser.add_argument("--alpha", type=float, default=1.0, help="weight for shallow loss")
    parser.add_argument("--beta", type=float, default=0.3, help="weight for deep loss")
    parser.add_argument("--log", type=str, default="distill_vitkd_log.csv", help="path to per-iteration CSV log")
    args = parser.parse_args()

    main(args)
