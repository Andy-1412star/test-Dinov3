#!/usr/bin/env python3
# tools/eval/dino_patch_retrieval.py
"""
Patch-level retrieval & visualization tools for DINOv3.

Modes:
  - build_db: extract patch tokens/features from images and save DB (.npz)
  - eval_recall: evaluate recall@k using the DB
  - heatmap: visualize similarity heatmaps between patch tokens and class centers or a query patch

This script tries to be robust: it will use your local dinov3 builder (if importable),
otherwise timm vit_small fallback, and finally torchvision fallback.

Example:
  python tools/eval/dino_patch_retrieval.py --mode build_db --data-dir /data/dataset --config /path/config.yaml --checkpoint /path/ckpt.pth --img-size 448 --out patch_db.npz
"""

import os
import sys
import math
import argparse
import yaml
import random
from pathlib import Path
from tqdm import tqdm
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

# try faiss
try:
    import faiss

    _has_faiss = True
except Exception:
    faiss = None
    _has_faiss = False


# ---------------------------
# Utility: load yaml config
# ---------------------------
def load_yaml_cfg(cfg_path):
    if cfg_path is None:
        return {}
    with open(cfg_path, 'r') as f:
        return yaml.safe_load(f)


# ---------------------------
# Positional embedding interpolation
# ---------------------------
def _interpolate_pos_embed(sd, model):
    """
    Interpolate pos_embed in state_dict sd to match model.pos_embed if needed.
    Works for common keys containing 'pos_embed' or 'positional'.
    Returns modified sd (in-place or copy).
    """
    if sd is None or not isinstance(sd, dict):
        return sd
    # find model pos tensor if present
    model_pos = None
    if hasattr(model, 'pos_embed'):
        try:
            model_pos = model.pos_embed.detach().cpu()
        except Exception:
            model_pos = None
    # look for keys
    for k in list(sd.keys()):
        if 'pos_embed' in k or 'positional' in k:
            old = sd[k]
            if not isinstance(old, torch.Tensor):
                continue
            old = old.detach().cpu()
            # normalize shapes -> (1, L, C) or (L, C)
            if old.ndim == 4:
                old = old.squeeze(0)
            if old.ndim == 3 and old.shape[0] == 1:
                old = old.squeeze(0)
            if model_pos is None:
                continue
            new = model_pos
            if new.ndim == 4:
                new = new.squeeze(0)
            if new.ndim == 3 and new.shape[0] == 1:
                new = new.squeeze(0)
            # if same shape skip
            if old.shape == new.shape:
                continue
            # expect old = (1 + old_grid, C) or (old_grid, C)
            if old.shape[0] <= 1 or new.shape[0] <= 1:
                # not expected; skip
                continue
            # separate cls token if present
            cls_old = old[:1]
            grid_old = old[1:]
            cls_new = new[:1]
            grid_new = new[1:]
            old_len = grid_old.shape[0]
            new_len = grid_new.shape[0]
            old_size = int(math.sqrt(old_len))
            new_size = int(math.sqrt(new_len))
            if old_size * old_size != old_len or new_size * new_size != new_len:
                # can't handle non-square grids
                continue
            C = grid_old.shape[1]
            grid_old = grid_old.transpose(0, 1).reshape(1, C, old_size, old_size)
            grid_new = F.interpolate(grid_old, size=(new_size, new_size), mode='bicubic', align_corners=False)
            grid_new = grid_new.reshape(C, new_size * new_size).transpose(0, 1)
            new_pos = torch.cat([cls_old, grid_new], dim=0).unsqueeze(0)
            sd[k] = new_pos
            print(f"[INFO] Interpolated pos_embed key '{k}' from {old_size}x{old_size} -> {new_size}x{new_size}")
    return sd


# ---------------------------
# Robust feature extractor wrapper
# ---------------------------
class FeatureExtractor(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def _try_call(self, fn, x):
        try:
            return fn(x)
        except Exception:
            return None

    def forward(self, x):
        base = self.base
        out = None

        # try common forward features
        if hasattr(base, "forward_features"):
            out = self._try_call(base.forward_features, x)

        # try forward_backbone / forward_encoder / extract_features
        if out is None and hasattr(base, "forward_backbone"):
            out = self._try_call(base.forward_backbone, x)
        if out is None and hasattr(base, "forward_encoder"):
            out = self._try_call(base.forward_encoder, x)
        if out is None and hasattr(base, "extract_features"):
            out = self._try_call(base.extract_features, x)
        if out is None and hasattr(base, "features"):
            out = self._try_call(base.features, x)

        # finally try direct call
        if out is None:
            out = self._try_call(base, x)

        # if dict-like, pick reasonable entry
        if isinstance(out, dict):
            for key in ("last_hidden_state", "hidden_states", "features", "tokens", "x", "out"):
                if key in out:
                    candidate = out[key]
                    if isinstance(candidate, (list, tuple)) and len(candidate) > 0:
                        candidate = candidate[-1]
                    out = candidate
                    break

        # if tuple/list, pick first tensor-like
        if isinstance(out, (list, tuple)):
            for cand in out:
                if isinstance(cand, torch.Tensor):
                    out = cand
                    break

        if out is None or not isinstance(out, torch.Tensor):
            # helpful debug message
            raise RuntimeError(
                f"model forward produced no usable tensor. base type={type(base)}; has_forward_features={hasattr(base, 'forward_features')}; has_forward_backbone={hasattr(base, 'forward_backbone')}")

        # Convert (B,C,H,W) -> (B, L, C)
        if out.ndim == 4:
            B, C, H, W = out.shape
            out = out.view(B, C, H * W).permute(0, 2, 1).contiguous()

        # If tokens include cls at pos0, keep as is for caller to remove or drop here
        # Many of our downstream steps expect tokens without cls -> drop if present
        if out.ndim == 3 and out.shape[1] > 1:
            # Common convention: first token is cls -> remove to keep only patch tokens
            # But if the model has no cls token and L is perfect square, we should keep
            # We do conservative: if shape[1] == (patch_grid^2 + 1), drop first token
            L = out.shape[1]
            # if L-1 is perfect square -> probably has cls
            if int(math.isqrt(L - 1)) ** 2 == (L - 1):
                out = out[:, 1:, :]

        return out


# ---------------------------
# Build model (dinov3 -> timm -> torchvision fallback)
# ---------------------------
def build_vit_small_like(cfg, checkpoint_path=None, device='cpu', img_size=448):
    """
    Build a vit_small-like model, override expected img size to img_size,
    load checkpoint (attempt to auto-find state_dict keys), and return FeatureExtractor wrapper.
    """
    model = None
    # try local dinov3 builder first
    try:
        import dinov3  # type: ignore
        if hasattr(dinov3, 'models') and hasattr(dinov3.models, 'build_model_from_cfg'):
            try:
                model = dinov3.models.build_model_from_cfg(cfg)
                print("[INFO] Built model using dinov3.models.build_model_from_cfg")
            except Exception as e:
                print("[WARN] dinov3 builder failed:", e)
                model = None
    except Exception:
        model = None

    # fallback to timm
    if model is None:
        try:
            import timm
            chosen = None
            for cand in ('vit_small_patch16_224', 'vit_small_patch16_384', 'vit_small_patch16_224_in21k'):
                if cand in timm.list_models():
                    chosen = cand;
                    break
            if chosen is None:
                for m in timm.list_models('*vit*small*'):
                    chosen = m;
                    break
            if chosen is None:
                raise RuntimeError("no vit_small-like model found in timm")
            # try create with img_size param if supported
            try:
                model = timm.create_model(chosen, pretrained=False, num_classes=0, global_pool='avg', img_size=img_size)
            except TypeError:
                model = timm.create_model(chosen, pretrained=False, num_classes=0, global_pool='avg')
            print(f"[INFO] Constructed timm model: {chosen}")
        except Exception as e:
            print("[WARN] timm unavailable or failed:", e)
            # last resort torchvision
            try:
                from torchvision.models import vit_b_16
                model = vit_b_16(pretrained=False)
                print("[WARN] Falling back to torchvision vit_b_16 (not ideal).")
            except Exception as e2:
                raise RuntimeError("Cannot construct a ViT model. Install timm or make dinov3 importable.") from e2

    # override model expected img size attributes to img_size (helps avoid the input-size assert)
    try:
        if img_size is not None:
            if hasattr(model, 'patch_embed') and hasattr(model.patch_embed, 'img_size'):
                try:
                    model.patch_embed.img_size = (img_size, img_size)
                except Exception:
                    model.patch_embed.img_size = img_size
            if hasattr(model, 'image_size'):
                try:
                    model.image_size = img_size
                except Exception:
                    try:
                        model.image_size = (img_size, img_size)
                    except Exception:
                        pass
            if hasattr(model, 'default_cfg') and isinstance(model.default_cfg, dict):
                model.default_cfg['input_size'] = (3, img_size, img_size)
            print(f"[INFO] Overrode model expected img size -> {img_size}")
    except Exception as e:
        print("[WARN] Unable to override model img size attributes:", e)

    # load checkpoint (auto find state dict)
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        sd = None
        if isinstance(ckpt, dict):
            for key in ('teacher', 'student', 'state_dict', 'model', 'model_state', 'state', 'net'):
                if key in ckpt:
                    sd = ckpt[key];
                    break
            if sd is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                sd = ckpt
        else:
            sd = None
        if sd is None:
            print(
                "[WARN] Could not auto-locate state_dict in checkpoint; attempting to use top-level checkpoint as state_dict")
            if isinstance(ckpt, dict):
                sd = ckpt
        if isinstance(sd, dict):
            # strip common prefixes
            def strip_prefix(state_dict, prefixes=('module.', 'model.', 'backbone.', 'student.', 'teacher.')):
                new = {}
                for k, v in state_dict.items():
                    nk = k
                    for p in prefixes:
                        if nk.startswith(p):
                            nk = nk[len(p):]
                    new[nk] = v
                return new

            sd2 = strip_prefix(sd)
            # interpolate pos_embed to match model
            try:
                sd2 = _interpolate_pos_embed(sd2, model)
            except Exception:
                pass
            try:
                model.load_state_dict(sd2, strict=False)
                print("[INFO] Loaded checkpoint into model (strict=False).")
            except Exception as e:
                print("[WARN] load_state_dict issues:", e)
        else:
            print("[WARN] No usable state_dict found in checkpoint; proceeding without weights")

    # wrap and return
    wrapped = FeatureExtractor(model)
    wrapped.to('cpu')
    wrapped.eval()
    return wrapped


# ---------------------------
# Build eval transform
# ---------------------------
def build_transforms_from_cfg(cfg, img_size=None):
    crops = cfg.get('crops', {}) or {}
    mean = crops.get('rgb_mean', [0.485, 0.456, 0.406])
    std = crops.get('rgb_std', [0.229, 0.224, 0.225])
    global_crop = crops.get('global_crops_size', None)
    if global_crop is None:
        global_crop = cfg.get('train', {}).get('global_crops_size', 224) or 224
    img_size = img_size or global_crop
    transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transform, img_size


# ---------------------------
# Dataset loader (ImageFolder)
# ---------------------------
def build_dataloaders(data_dir, transform, batch_size=64, workers=8):
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        # allow top-level folder of images (no train/val)
        # but for build_db we expect train/val structure; caller should ensure
        pass
    train_ds = datasets.ImageFolder(root=train_dir, transform=transform)
    val_ds = datasets.ImageFolder(root=val_dir, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    return train_loader, val_loader, train_ds.classes


# ---------------------------
# Feature extraction helper
# ---------------------------
@torch.no_grad()
def extract_features(model, loader, device):
    feats = []
    labels = []
    paths = []
    dataset = loader.dataset
    idx = 0
    for imgs, labs in tqdm(loader, desc="Extracting features"):
        imgs = imgs.to(device)
        out = model(imgs)  # expected (B, L, C) or (B, C, H, W) turned into (B, L, C)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = out.detach().cpu()
        # If (B, L, C) -> get global pooled (mean over tokens) as feature for classification-level tasks
        if out.ndim == 3:
            out_pooled = out.mean(dim=1)
        elif out.ndim == 2:
            out_pooled = out
        else:
            # fallback (shouldn't happen)
            out_pooled = out.view(out.shape[0], -1)
        feats.append(out_pooled)
        labels.append(labs)
        # not collecting paths here
        idx += imgs.shape[0]
    feats = torch.cat(feats, dim=0).numpy()
    labels = torch.cat(labels, dim=0).numpy()
    return feats, labels


# ---------------------------
# k-NN evaluation
# ---------------------------
def knn_eval(train_feats, train_labels, val_feats, val_labels, k=20, use_faiss=False):
    def l2_normalize(x):
        x = x.astype(np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x / norms

    X_train = l2_normalize(train_feats)
    X_val = l2_normalize(val_feats)

    if use_faiss and _has_faiss:
        d = X_train.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(X_train.astype(np.float32))
        D, I = index.search(X_val.astype(np.float32), k)
    else:
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=k, metric='cosine').fit(X_train)
        distances, indices = nbrs.kneighbors(X_val)
        I = indices

    preds = []
    for neigh_idx in I:
        neigh_labels = train_labels[neigh_idx]
        vals, counts = np.unique(neigh_labels, return_counts=True)
        pred = vals[np.argmax(counts)]
        preds.append(pred)
    preds = np.array(preds)
    acc = (preds == val_labels).mean()
    per_class = {}
    classes = np.unique(val_labels)
    for c in classes:
        mask = (val_labels == c)
        per_class[c] = float((preds[mask] == c).mean()) if mask.sum() > 0 else 0.0
    return acc, per_class, preds


# ---------------------------
# Build DB mode: patch-level DB
# ---------------------------
@torch.no_grad()
def build_db_mode(args):
    cfg = load_yaml_cfg(args.config) if args.config else {}
    device = args.device
    model = build_vit_small_like(cfg, checkpoint_path=args.checkpoint, device=device, img_size=args.img_size)
    transform, img_size = build_transforms_from_cfg(cfg, img_size=args.img_size)
    print(f"[INFO] Eval img_size={img_size}, transform ready.")

    train_dir = os.path.join(args.data_dir, "train")
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"train folder not found under {args.data_dir}")

    ds = datasets.ImageFolder(root=train_dir, transform=transform)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    classes = ds.classes
    print(f"[INFO] Found classes: {classes}")

    all_feats = []
    all_labels = []
    all_img_ids = []
    all_coords = []
    img_id = 0

    # iterate
    for imgs, labs in tqdm(loader, desc="Extracting tokens"):
        imgs = imgs.to(args.device)
        out = model(imgs)  # (B, L, C)
        if isinstance(out, torch.Tensor):
            if out.ndim == 3:
                B, L, C = out.shape
                toks = out.cpu().numpy()
                # check if cls included was removed by wrapper; assume out is patch tokens
                grid_size = int(math.sqrt(L))
                for bi in range(B):
                    t = toks[bi]  # (L, C)
                    n_tokens = t.shape[0]
                    indices = np.arange(n_tokens)
                    if args.max_patches_per_image and n_tokens > args.max_patches_per_image:
                        sel = np.random.choice(n_tokens, size=args.max_patches_per_image, replace=False)
                        t = t[sel]
                        indices = sel
                    # coords
                    coords = [(int(idx // grid_size), int(idx % grid_size)) for idx in indices]
                    all_feats.append(t.astype(np.float32))
                    all_labels.append(np.full(t.shape[0], int(labs[bi].item()), dtype=np.int32))
                    all_img_ids.append(np.full(t.shape[0], img_id, dtype=np.int32))
                    all_coords.append(np.array(coords, dtype=np.int32))
                    img_id += 1
            else:
                raise RuntimeError(f"unexpected tensor shape from model: {out.shape}")
        else:
            raise RuntimeError("model output not tensor")

    feats = np.concatenate(all_feats, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    img_ids = np.concatenate(all_img_ids, axis=0)
    coords = np.concatenate(all_coords, axis=0)

    print(f"[INFO] total patches: {feats.shape[0]}, dim: {feats.shape[1]}")

    if args.sample_ratio and args.sample_ratio < 1.0:
        n = feats.shape[0]
        k = int(n * args.sample_ratio)
        sel = np.random.choice(n, size=k, replace=False)
        feats = feats[sel];
        labels = labels[sel];
        img_ids = img_ids[sel];
        coords = coords[sel]
        print(f"[INFO] sampled {k} patches (ratio {args.sample_ratio})")

    np.savez_compressed(args.out, feats=feats, labels=labels, img_ids=img_ids, coords=coords, classes=classes)
    print("[INFO] saved DB ->", args.out)


# ---------------------------
# Eval recall mode
# ---------------------------
def eval_recall_mode(args):
    data = np.load(args.db, allow_pickle=True)
    feats = data['feats']
    labels = data['labels']
    img_ids = data['img_ids']
    classes = list(data['classes'])
    n = feats.shape[0]
    print(f"[INFO] DB loaded: {n} patches, dim {feats.shape[1]}, classes {classes}")

    qn = min(args.queries, n)
    rng = np.random.default_rng(seed=args.seed)
    qidx = rng.choice(n, size=qn, replace=False)

    if args.use_faiss and _has_faiss:
        d = feats.shape[1]
        index = faiss.IndexFlatIP(d)
        xf = feats.astype('float32')
        faiss.normalize_L2(xf)
        index.add(xf)

        def search(xq, k):
            xq = xq.astype('float32')
            faiss.normalize_L2(xq)
            D, I = index.search(xq, k)
            return I
    else:
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=args.max_k, metric='cosine').fit(feats)

        def search(xq, k):
            dists, inds = nbrs.kneighbors(xq, n_neighbors=k)
            return inds

    ks = sorted([int(x) for x in args.k_list])
    results = {k: 0 for k in ks}
    for i in tqdm(qidx, desc="Retrieval eval"):
        qf = feats[i:i + 1]
        qlabel = int(labels[i])
        qimg = int(img_ids[i])
        I = search(qf, args.max_k)[0]
        for k in ks:
            topk = I[:k]
            if args.exclude_same_image:
                topk = [j for j in topk if int(img_ids[j]) != qimg]
            hit = any(int(labels[j]) == qlabel for j in topk)
            if hit:
                results[k] += 1
    for k in ks:
        val = results[k] / qn
        print(f"Recall@{k}: {val * 100:.2f}% ({results[k]}/{qn})")


# ---------------------------
# Heatmap mode
# ---------------------------
@torch.no_grad()
def heatmap_mode(args):
    cfg = load_yaml_cfg(args.config) if args.config else {}
    model = build_vit_small_like(cfg, checkpoint_path=args.checkpoint, device=args.device, img_size=args.img_size)
    transform, img_size = build_transforms_from_cfg(cfg, img_size=args.img_size)
    data = np.load(args.db, allow_pickle=True) if args.db else None
    class_centers = None
    classes = None
    if data is not None:
        feats = data['feats'];
        labels = data['labels'];
        classes = list(data['classes'])
        C = feats.shape[1]
        class_centers = np.zeros((len(classes), C), dtype=np.float32)
        for cid in range(len(classes)):
            mask = labels == cid
            if mask.sum() == 0: continue
            v = feats[mask].mean(axis=0)
            v = v / (np.linalg.norm(v) + 1e-8)
            class_centers[cid] = v

    img = Image.open(args.img).convert('RGB')
    img_t = transform(img).unsqueeze(0).to(args.device)
    out = model(img_t)
    if isinstance(out, torch.Tensor):
        if out.ndim == 3:
            toks = out.cpu().numpy()[0]
            if int(math.isqrt(toks.shape[0])) ** 2 == toks.shape[0]:
                grid_size = int(math.isqrt(toks.shape[0]))
            else:
                # if tokens correspond to patches including cls removed earlier, try square
                grid_size = int(math.isqrt(toks.shape[0]))
        else:
            raise RuntimeError("unexpected model output")
    else:
        raise RuntimeError("model output not tensor")

    norms = np.linalg.norm(toks, axis=1, keepdims=True);
    norms[norms == 0] = 1
    toks_n = toks / norms

    os.makedirs(args.out_dir, exist_ok=True)
    if args.class_names:
        for name in args.class_names:
            if classes is None:
                print("[WARN] no DB provided; class centers unavailable")
                continue
            if name not in classes:
                print(f"[WARN] class {name} not in DB classes {classes}")
                continue
            cid = classes.index(name)
            center = class_centers[cid]
            sim = toks_n.dot(center)
            grid = sim.reshape(grid_size, grid_size)
            import cv2
            heat = cv2.resize(grid, (img.width, img.height), interpolation=cv2.INTER_CUBIC)
            hm = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
            ax.imshow(img);
            ax.imshow(hm, cmap='jet', alpha=0.5);
            ax.axis('off')
            outp = os.path.join(args.out_dir, f"heat_{name}_{Path(args.img).stem}.png")
            plt.savefig(outp, bbox_inches='tight', pad_inches=0)
            plt.close(fig)
            print("[INFO] saved", outp)
    elif args.query_patch:
        x, y, w, h = args.query_patch
        crop = img.crop((x, y, x + w, y + h))
        crop_t = transform(crop).unsqueeze(0).to(args.device)
        outq = model(crop_t)
        if isinstance(outq, torch.Tensor):
            if outq.ndim == 3:
                qvec = outq.cpu().numpy().mean(axis=1).squeeze()
            else:
                qvec = outq.cpu().numpy().reshape(-1)
        else:
            raise RuntimeError("unexpected query output")
        qvec = qvec / (np.linalg.norm(qvec) + 1e-8)
        sim = toks_n.dot(qvec)
        grid = sim.reshape(grid_size, grid_size)
        import cv2
        heat = cv2.resize(grid, (img.width, img.height), interpolation=cv2.INTER_CUBIC)
        hm = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(img);
        ax.imshow(hm, cmap='jet', alpha=0.5);
        ax.axis('off')
        outp = os.path.join(args.out_dir, f"heat_query_{Path(args.img).stem}.png")
        plt.savefig(outp, bbox_inches='tight', pad_inches=0);
        plt.close(fig)
        print("[INFO] saved", outp)
    else:
        print("[WARN] nothing to visualize: specify --class_names or --query_patch")


# ---------------------------
# Argparse
# ---------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["build_db", "eval_recall", "heatmap"], required=True)
    p.add_argument("--data-dir", type=str, help="dataset root with train/val subfolders")
    p.add_argument("--config", type=str, help="path to train config.yaml (optional)")
    p.add_argument("--checkpoint", type=str, help="path to dino checkpoint (optional)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--img-size", type=int, default=None, help="override img size from config")
    # build_db
    p.add_argument("--batch-size", default=64, type=int)
    p.add_argument("--workers", default=8, type=int)
    p.add_argument("--out", default="patch_db.npz", type=str)
    p.add_argument("--max-patches-per-image", default=None, type=int)
    p.add_argument("--sample-ratio", default=1.0, type=float)
    # eval_recall
    p.add_argument("--db", type=str, default=None)
    p.add_argument("--queries", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k_list", nargs="+", default=[1, 5, 10])
    p.add_argument("--max_k", default=10, type=int)
    p.add_argument("--exclude_same_image", action="store_true")
    p.add_argument("--use_faiss", action="store_true")
    p.add_argument("--max_k_arg", type=int, default=10)  # backward compat
    # heatmap
    p.add_argument("--img", type=str, help="image for heatmap")
    p.add_argument("--class_names", nargs="+", help="which class centers to visualize (names)")
    p.add_argument("--query_patch", nargs=4, type=int, help="query patch x y w h")
    p.add_argument("--out_dir", type=str, default="./heatmaps")
    return p.parse_args()


# ---------------------------
# Main
# ---------------------------
def main():
    args = parse_args()
    # normalize some args
    if args.img_size is None and args.config:
        cfg = load_yaml_cfg(args.config)
        args.img_size = cfg.get('crops', {}).get('global_crops_size', None) or args.img_size
    if args.mode == "build_db":
        build_db_mode(args)
    elif args.mode == "eval_recall":
        if args.db is None:
            raise ValueError("eval_recall requires --db")
        # ensure k_list is list of ints
        args.k_list = [int(x) for x in args.k_list]
        args.max_k = max(args.max_k, max(args.k_list))
        eval_recall_mode(args)
    elif args.mode == "heatmap":
        if args.img is None:
            raise ValueError("heatmap requires --img")
        heatmap_mode(args)
    else:
        raise RuntimeError("unknown mode")


if __name__ == "__main__":
    main()
