# tools/distill_teacher_to_yolo_backbone.py
"""
Feature distillation: DINOv3 teacher -> YOLO backbone student
"""
import csv
import time
from pathlib import Path
import argparse
import os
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
def register_hook(module, feat_dict, name):
    def hook(_, __, output):
        feat_dict[name] = output.detach()
    return module.register_forward_hook(hook)


# ---------------- Train loop ----------------
def train_distill(
    teacher,
    student,
    dataloader,
    device,
    teacher_feats,
    student_feats,
    epochs=20,
    lr=1e-4,
    log_path=None,  
):
    teacher.eval()
    student.train()

    # freeze teacher params (no grads)
    for p in teacher.parameters():
        p.requires_grad = False

    optimizer = optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    student_proj = None

    # prepare CSV writer if requested
    csv_file = None
    csv_writer = None
    global_step = 0
    if log_path is not None:
        log_path = Path(log_path)
        first_write = not log_path.exists()
        csv_file = open(log_path, "a", newline="")
        csv_writer = csv.writer(csv_file)
        if first_write:
            csv_writer.writerow(["epoch", "iter", "global_step", "loss", "mean_cos", "timestamp"])

    for epoch in range(epochs):
        total_loss = 0.0
        n_images = 0

        # for epoch-level cos stats if you still want them
        cos_sum_all = 0.0
        cos_count_all = 0

        for it, imgs in enumerate(dataloader):
            imgs = imgs.to(device)

            # forward teacher
            with torch.no_grad():
                _ = teacher(imgs)

            # forward student
            _ = student(imgs)

            t_feat = teacher_feats.get("t_feat", None)
            s_feat = student_feats.get("s_feat", None)
            if t_feat is None or s_feat is None:
                raise RuntimeError("t_feat or s_feat is None - check hook registration and that hooks fired.")

            # ViT tokens -> spatial map if needed
            if t_feat.dim() == 3:
                B, N, C = t_feat.shape
                H = W = int(N ** 0.5)
                t_feat = t_feat.transpose(1, 2).reshape(B, C, H, W)

            t_feat = t_feat.to(device)
            s_feat = s_feat.to(device)

            # create projection if needed
            if student_proj is None:
                in_ch = s_feat.shape[1]
                out_ch = t_feat.shape[1]
                if in_ch != out_ch:
                    student_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False).to(device)
                    nn.init.kaiming_normal_(student_proj.weight, mode="fan_out", nonlinearity="relu")
                    optimizer.add_param_group({'params': student_proj.parameters()})
                    print(f"[Info] Created student_proj 1x1: {in_ch} -> {out_ch} and added to optimizer.")
                else:
                    student_proj = None
                    print(f"[Info] No channel mismatch: student channels {in_ch}, teacher channels {out_ch}. No proj created.")

            # spatial align
            if t_feat.shape[-2:] != s_feat.shape[-2:]:
                t_feat = F.interpolate(t_feat, size=s_feat.shape[-2:], mode="bilinear", align_corners=False)

            if student_proj is not None:
                s_feat_mapped = student_proj(s_feat)
            else:
                s_feat_mapped = s_feat

            # normalize & loss
            t_norm = F.normalize(t_feat, dim=1)
            s_norm = F.normalize(s_feat_mapped, dim=1)

            loss = F.mse_loss(s_norm, t_norm)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # compute per-iteration mean cosine 
            with torch.no_grad():
                cos_map = (s_norm * t_norm).sum(dim=1)  # (B,H,W)
                mean_cos = float(cos_map.mean().item())

            # write to CSV (if enabled)
            if csv_writer is not None:
                ts = time.time()
                global_step += 1
                csv_writer.writerow([epoch + 1, it + 1, global_step, float(loss.item()), mean_cos, ts])
                # flush occasionally to avoid losing logs if crash
                if global_step % 20 == 0:
                    csv_file.flush()

            # accumulate for epoch summary
            total_loss += loss.item() * imgs.size(0)
            n_images += imgs.size(0)
            with torch.no_grad():
                cos_sum_all += float(cos_map.sum().item())
                cos_count_all += cos_map.numel()

        # epoch summary print
        epoch_loss = total_loss / max(1, n_images)
        epoch_mean_cos = (cos_sum_all / cos_count_all) if cos_count_all > 0 else float("nan")
        print(f"[Epoch {epoch+1}] avg_loss={epoch_loss:.6f}  avg_cos={epoch_mean_cos:.4f}")

    # close csv file
    if csv_file is not None:
        csv_file.close()




# ---------------- Main ----------------
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ========= 1. Load DINOv3 teacher =========
    from omegaconf import OmegaConf
    from dinov3.models import build_model_for_eval

    cfg = OmegaConf.load(args.dino_cfg)

    teacher = build_model_for_eval(cfg, args.teacher_ckpt, shard_unsharded_model=False)

    teacher = teacher.to(device)
    teacher.eval()

    # ========= 2. Load YOLO student =========
    from ultralytics import YOLO

    y = YOLO(args.yolo_ckpt)
    student = y.model.to(device)

    # ========= 3. Choose hook layers =========
    # teacher: use patch_embed (token output). script will reshape to spatial map.
    teacher_hook_module = teacher.patch_embed

    # student: try middle backbone conv; fallback to whole student object
    try:
        student_hook_module = student.model[10]
    except Exception:
        student_hook_module = student

    print("Using teacher hook:", teacher_hook_module)
    print("Using student hook:", student_hook_module)

    teacher_feats = {}
    student_feats = {}

    h1 = register_hook(teacher_hook_module, teacher_feats, "t_feat")
    h2 = register_hook(student_hook_module, student_feats, "s_feat")

    # ========= Data =========
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])

    dataset = UnlabeledImageFolder(args.unlabeled_root, transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
    )

    # ========= Train =========
    train_distill(
        teacher,
        student,
        loader,
        device,
        teacher_feats,
        student_feats,
        epochs=args.epochs,
        lr=args.lr,
        log_path=args.log,
    )

    h1.remove()
    h2.remove()

    # ========= Save =========
    torch.save({"model": student.state_dict()}, args.out)
    print("Saved distilled backbone to:", args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_ckpt", type=str, required=True)
    parser.add_argument("--dino_cfg", type=str, required=True)
    parser.add_argument("--yolo_ckpt", type=str, default="yolo11s.pt")
    parser.add_argument("--unlabeled_root", type=str, required=True)
    parser.add_argument("--out", type=str, default="yolo_backbone_distilled.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--log", type=str, default="distill_log.csv", help="path to per-iteration CSV log")
    args = parser.parse_args()

    main(args)
