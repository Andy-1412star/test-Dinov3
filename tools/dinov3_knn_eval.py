#!/usr/bin/env python3
# dinov3_knn_eval.py
"""
k-NN evaluation for a DINOv3-trained backbone, forcing vit_small (patch16, img 448) usage when possible.

Usage example:
python dinov3_knn_eval.py \
  --data-dir /path/to/dataset \
  --config /path/to/config.yaml \
  --checkpoint /path/to/checkpoint.pth \
  --device cuda \
  --batch-size 64 \
  --k 20 \
  --save-feats /tmp/dinov3_feats

Dataset layout expected (ImageFolder style):
dataset/
├─ train/
│  ├─ soybean/
│  ├─ rice/
│  └─ corn/
└─ val/
   ├─ soybean/
   ├─ rice/
   └─ corn/
"""
import os
import sys
import argparse
import yaml
import math
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from tqdm import tqdm
import numpy as np

# sklearn for kNN / metrics
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# optional faiss
try:
    import faiss
    _has_faiss = True
except Exception:
    _has_faiss = False

# ---------------------
# Helpers: config read
# ---------------------
def load_yaml_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    return cfg

# ---------------------
# Pos-embed interpolation helper
# ---------------------
def _interpolate_pos_embed(sd, model):
    """
    Find pos_embed in state_dict sd and interpolate to model.pos_embed shape if needed.
    """
    # find model pos_embed tensor if exists
    model_pos = None
    if hasattr(model, 'pos_embed'):
        try:
            model_pos = model.pos_embed.detach().cpu()
        except Exception:
            model_pos = None

    # try common nested names: patch_embed.img_size etc not used here
    if model_pos is None:
        return sd  # nothing to do

    for k in list(sd.keys()):
        if 'pos_embed' in k or 'positional' in k:
            old = sd[k]
            if not isinstance(old, torch.Tensor):
                continue
            old = old.detach().cpu()
            # handle shapes like (1, L, C) or (L, C)
            if old.ndim == 4:
                old = old.squeeze(0)
            if old.ndim == 3 and old.shape[0] == 1:
                old = old.squeeze(0)
            # model_pos -> normalize to (L_new, C)
            new = model_pos
            if new.ndim == 4:
                new = new.squeeze(0)
            if new.ndim == 3 and new.shape[0] == 1:
                new = new.squeeze(0)
            # if shapes match, nothing to do
            if old.shape == new.shape:
                continue
            # assume cls token + grid tokens
            if old.shape[0] <= 1 or new.shape[0] <= 1:
                continue
            cls_old = old[:1]
            grid_old = old[1:]
            cls_new = new[:1]
            grid_new = new[1:]
            old_len = grid_old.shape[0]
            new_len = grid_new.shape[0]
            old_size = int(math.sqrt(old_len))
            new_size = int(math.sqrt(new_len))
            if old_size * old_size != old_len or new_size * new_size != new_len:
                # not square grid -> skip interpolation
                continue
            C = grid_old.shape[1]
            # reshape (1, C, H, W)
            grid_old = grid_old.transpose(0,1).reshape(1, C, old_size, old_size)
            grid_new = F.interpolate(grid_old, size=(new_size, new_size), mode='bicubic', align_corners=False)
            grid_new = grid_new.reshape(C, new_size*new_size).transpose(0,1)
            new_pos = torch.cat([cls_old, grid_new], dim=0).unsqueeze(0)
            sd[k] = new_pos
            print(f"[INFO] Interpolated pos_embed key '{k}' from {old_size}x{old_size} -> {new_size}x{new_size}")
    return sd

# ---------------------
# Load model forcing vit_small (patch16) if possible
# ---------------------
def load_model_force_vitsmall(cfg, checkpoint_path=None, device='cpu', img_size_override=448):
    """
    Construct a vit_small (patch16) backbone when possible, load checkpoint,
    and interpolate pos_embed if needed. Return FeatureWrapper(model) on device.
    """
    model = None
    # 1) try to use dinov3 repo builder if importable
    try:
        import dinov3  # type: ignore
        if hasattr(dinov3, 'models') and hasattr(dinov3.models, 'build_model_from_cfg'):
            try:
                model = dinov3.models.build_model_from_cfg(cfg)
                print("[INFO] Built model using dinov3.models.build_model_from_cfg")
            except Exception:
                model = None
    except Exception:
        model = None

    # 2) fallback: try timm vit_small_patch16
    if model is None:
        try:
            import timm
            chosen = None
            candidates = [
                'vit_small_patch16_224', 'vit_small_patch16_384', 'vit_small_patch16_224_in21k',
                'vit_small_patch16_448'  # some timm versions may have 448 variant
            ]
            for cand in candidates:
                if cand in timm.list_models():
                    chosen = cand
                    break
            if chosen is None:
                # choose first small-like vit
                for m in timm.list_models('*vit*small*'):
                    chosen = m
                    break
            if chosen is None:
                raise RuntimeError("No vit_small-like model found in timm.")
            # try to create with img_size if supported
            try:
                model = timm.create_model(chosen, pretrained=False, num_classes=0, global_pool='avg', img_size=img_size_override)
            except TypeError:
                model = timm.create_model(chosen, pretrained=False, num_classes=0, global_pool='avg')
            print(f"[INFO] Constructed timm model: {chosen}")
        except Exception as e:
            print("[WARN] timm not available or model creation failed:", e)
            # 3) last resort: torchvision vit_b_16
            try:
                from torchvision.models import vit_b_16
                model = vit_b_16(pretrained=False)
                print("[WARN] Falling back to torchvision vit_b_16 (not ideal).")
            except Exception as e2:
                raise RuntimeError("Cannot construct a ViT model. Install timm or make dinov3 importable.") from e2

    # move model to cpu for weight ops and set eval later
    model.to('cpu')

    # Load checkpoint and attempt to extract state_dict
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        sd = None
        if isinstance(ckpt, dict):
            for key in ('teacher','student','state_dict','model','model_state','state','net'):
                if key in ckpt:
                    sd = ckpt[key]
                    break
            if sd is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                sd = ckpt
        else:
            sd = None

        if sd is None:
            print("[WARN] Could not auto-locate state_dict in checkpoint; attempting to use top-level checkpoint as state_dict")
            if isinstance(ckpt, dict):
                sd = ckpt

        if isinstance(sd, dict):
            def strip_prefix(state_dict, prefixes=('module.','model.','backbone.','student.','teacher.')):
                new = {}
                for k,v in state_dict.items():
                    nk = k
                    for p in prefixes:
                        if nk.startswith(p):
                            nk = nk[len(p):]
                    new[nk] = v
                return new
            sd2 = strip_prefix(sd)
            # interpolate pos_embed keys to match model
            sd2 = _interpolate_pos_embed(sd2, model)
            # load into model with strict=False
            try:
                model.load_state_dict(sd2, strict=False)
                print("[INFO] Loaded checkpoint weights into model (strict=False).")
            except Exception as e:
                print("[WARN] load_state_dict encountered issues:", e)
        else:
            print("[WARN] No state_dict found; skipping weights loading.")

    # Wrap to produce pooled features
    class FeatureWrapper(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
        def forward(self, x):
            out = None
            try:
                out = self.base(x)
            except Exception:
                out = None
            if out is None and hasattr(self.base, 'forward_features'):
                try:
                    out = self.base.forward_features(x)
                except Exception:
                    out = None
            if out is None and hasattr(self.base, 'features'):
                try:
                    out = self.base.features(x)
                except Exception:
                    out = None
            if out is None:
                # final attempt
                out = self.base(x)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if out.ndim == 4:
                out = out.mean(dim=(2,3))
            elif out.ndim == 3:
                out = out.mean(dim=1)
            return out

    wrapped = FeatureWrapper(model)
    wrapped.to(device)
    wrapped.eval()
    return wrapped

# ---------------------
# Build transforms from config
# ---------------------
def build_transforms_from_cfg(cfg, override_img_size=None):
    crops = cfg.get('crops', {}) or {}
    mean = crops.get('rgb_mean', [0.485, 0.456, 0.406])
    std = crops.get('rgb_std', [0.229, 0.224, 0.225])
    global_crop = crops.get('global_crops_size', None)
    if global_crop is None:
        global_crop = cfg.get('train', {}).get('global_crops_size', 224) or 224
    img_size = override_img_size or global_crop
    transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.15), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transform, img_size

# ---------------------
# Feature extraction
# ---------------------
@torch.no_grad()
def extract_features(model, loader, device):
    feats = []
    labels = []
    paths = []
    dataset = loader.dataset
    idx = 0
    for imgs, labs in tqdm(loader, desc="Extracting features"):
        imgs = imgs.to(device)
        out = model(imgs)
        if isinstance(out, (tuple, list)):
            out = out[0]
        out = out.detach().cpu()
        feats.append(out)
        labels.append(labs)
        start = idx
        end = idx + imgs.shape[0]
        if hasattr(dataset, 'samples'):
            batch_paths = [p for p, _ in dataset.samples[start:end]]
            paths.extend(batch_paths)
        else:
            paths.extend([None] * imgs.shape[0])
        idx = end
    feats = torch.cat(feats, dim=0).numpy()
    labels = torch.cat(labels, dim=0).numpy()
    return feats, labels, paths

# ---------------------
# k-NN evaluation (cosine)
# ---------------------
def knn_eval(train_feats, train_labels, val_feats, val_labels, k=20, use_faiss=False):
    def l2_normalize(x):
        x = x.astype(np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms==0] = 1.0
        return x / norms

    X_train = l2_normalize(train_feats)
    X_val = l2_normalize(val_feats)

    if use_faiss and _has_faiss:
        d = X_train.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(X_train.astype(np.float32))
        D, I = index.search(X_val.astype(np.float32), k)
    else:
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

# ---------------------
# Main
# ---------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=str, help="dataset root with train/val subfolders")
    parser.add_argument("--config", required=True, type=str, help="path to training config.yaml (dinov3 style)")
    parser.add_argument("--checkpoint", required=True, type=str, help="path to checkpoint .pth (teacher/student/state_dict)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--k", default=20, type=int)
    parser.add_argument("--use-faiss", action="store_true", help="use faiss for kNN (if installed)")
    parser.add_argument("--save-feats", default=None, type=str, help="optional dir to save extracted features (.npy)")
    parser.add_argument("--override-img-size", default=None, type=int, help="override img size from config")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    print("[INFO] Loaded config from", args.config)

    # Build model first to detect model expected size if needed
    model = load_model_force_vitsmall(cfg, checkpoint_path=args.checkpoint, device=args.device, img_size_override=args.override_img_size or 448)
    print("[INFO] Model ready on device:", args.device)

    # Build eval transform; adapt to model expectation if possible
    transform, cfg_img_size = build_transforms_from_cfg(cfg, override_img_size=args.override_img_size)
    # detect expected img size from underlying base model if attribute present
    expected_img_size = None
    base_model = getattr(model, 'base', model)
    # check common attributes
    if hasattr(base_model, 'image_size'):
        v = getattr(base_model, 'image_size')
        if isinstance(v, (tuple, list)):
            expected_img_size = int(v[0])
        else:
            expected_img_size = int(v)
    else:
        # try patch_embed.img_size if available
        if hasattr(base_model, 'patch_embed'):
            pe = getattr(base_model, 'patch_embed')
            if hasattr(pe, 'img_size'):
                v = getattr(pe, 'img_size')
                if isinstance(v, (tuple, list)):
                    expected_img_size = int(v[0])
                else:
                    expected_img_size = int(v)
    if expected_img_size is not None and expected_img_size != cfg_img_size:
        print(f"[WARN] Model expects image size {expected_img_size} but config eval img_size={cfg_img_size}. Overriding eval img size to match model.")
        transform, img_size = build_transforms_from_cfg(cfg, override_img_size=expected_img_size)
    else:
        img_size = cfg_img_size
    print(f"[INFO] Eval img_size={img_size}, transform ready.")

    # build datasets and loaders
    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(f"train/val folders not found under {args.data_dir}")

    train_ds = datasets.ImageFolder(root=train_dir, transform=transform)
    val_ds = datasets.ImageFolder(root=val_dir, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    classes = train_ds.classes
    print(f"[INFO] Found classes: {classes}")

    # extract features
    print("[INFO] Extracting train features...")
    train_feats, train_labels, train_paths = extract_features(model, train_loader, device=args.device)
    print("[INFO] Extracting val features...")
    val_feats, val_labels, val_paths = extract_features(model, val_loader, device=args.device)

    print("[INFO] Feature shapes:", train_feats.shape, val_feats.shape)
    # optional save
    if args.save_feats:
        os.makedirs(args.save_feats, exist_ok=True)
        np.save(os.path.join(args.save_feats, "train_feats.npy"), train_feats)
        np.save(os.path.join(args.save_feats, "train_labels.npy"), train_labels)
        np.save(os.path.join(args.save_feats, "val_feats.npy"), val_feats)
        np.save(os.path.join(args.save_feats, "val_labels.npy"), val_labels)
        print(f"[INFO] Saved features to {args.save_feats}")

    # run kNN
    print(f"[INFO] Running k-NN (k={args.k}) ... (faiss enabled: {args.use_faiss and _has_faiss})")
    acc, per_class, preds = knn_eval(train_feats, train_labels, val_feats, val_labels, k=args.k, use_faiss=(args.use_faiss and _has_faiss))
    print(f"\n=== k-NN (k={args.k}) overall accuracy: {acc*100:.2f}% ===\n")
    per_class_named = {classes[int(k)]: v for k, v in per_class.items()}
    print("Per-class accuracy:")
    for cname, v in per_class_named.items():
        print(f"  {cname}: {v*100:.2f}%")

    print("\nClassification report (val):")
    print(classification_report(val_labels, preds, target_names=classes, digits=4))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(val_labels, preds))

if __name__ == "__main__":
    main()