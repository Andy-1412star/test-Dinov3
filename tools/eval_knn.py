#!/usr/bin/env python3
# knn_eval_dinov3.py
"""
k-NN evaluation script for a trained dinov3 backbone.

Usage example:
python knn_eval_dinov3.py \
  --data-dir /path/to/dataset \
  --checkpoint /path/to/checkpoint.pth \
  --model-type vits16 \
  --device cuda \
  --batch-size 64 \
  --k 20

If you don't have a checkpoint (but have a backbone exported as a torch state_dict),
point --checkpoint to that file. You may need to adapt load_backbone() if your
checkpoint layout is special.
"""
import os
import argparse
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

# Optional: try to import faiss for large-scale speed
try:
    import faiss
    _has_faiss = True
except Exception:
    _has_faiss = False


def load_backbone(checkpoint_path: str, model_type: str = "vits16", device="cpu"):
    """
    Try to load a backbone compatible with dinov3:
    - If you have the dinov3 repo installed and a checkpoint produced by it,
      you may import the model from dinov3 and load state_dict.
    - Otherwise try to load a state_dict and build a minimal ViT (if available).
    NOTE: adapt this function if your checkpoint format is custom.

    Returns: a torch.nn.Module on device that maps images -> (N, C) feature vectors (before normalization).
    """
    # Option A: if dinov3 repo is importable, use its model builder
    try:
        # try importing official builder (path depends on repo)
        # This block will work if you installed dinov3 with pip -e . or added repo to PYTHONPATH
        from dinov3 import models as dinov3_models  # type: ignore
        # We'll try common factory name; you may need to change if repo differs
        if hasattr(dinov3_models, 'build_vit_backbone'):
            model = dinov3_models.build_vit_backbone(model_type)
        else:
            # fallback to generic constructor if exists
            model = dinov3_models.__dict__.get(model_type, None)
            if callable(model):
                model = model()
            else:
                raise Exception("dinov3 models importable but no builder found; adapt load_backbone()")
        print("Loaded model builder from dinov3 repo.")
    except Exception:
        # Option B: try torchvision's ViT (PyTorch >= 2.0) as fallback, or a tiny convnet
        try:
            # torchvision.models has vit_b_16, vit_s_16 etc depending on version
            from torchvision.models import vit_b_16, vit_l_16  # try import
            if model_type.startswith("vitb") or model_type.startswith("vit_b"):
                model = vit_b_16(pretrained=False)
            else:
                # try a small ViT; if not available, raise
                model = vit_b_16(pretrained=False)
            print("Using torchvision ViT as backbone (no pretrained weights).")
        except Exception:
            # final fallback: small CNN backbone
            from torchvision.models import resnet18
            m = resnet18(pretrained=False)
            # remove final fc
            m.fc = torch.nn.Identity()
            model = m
            print("Using ResNet18 fallback backbone (no pretrained weights).")

    # Now try to load checkpoint
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        # try heuristics to find the right state_dict
        sd = None
        if isinstance(ckpt, dict):
            # common keys: 'state_dict', 'model', 'teacher', 'student'
            for key in ('state_dict', 'model', 'net', 'state'):
                if key in ckpt:
                    sd = ckpt[key]
                    break
            # some checkpts have nested signs like 'student'->'state_dict'
            if sd is None:
                for key in ('student', 'teacher'):
                    if key in ckpt and isinstance(ckpt[key], dict):
                        cand = ckpt[key]
                        # inner common keys
                        for inner in ('state_dict','model','net'):
                            if inner in cand:
                                sd = cand[inner]
                                break
                        if sd is not None:
                            break
            # if still None, maybe the ckpt itself is a state_dict
            if sd is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
                sd = ckpt
        else:
            sd = None

        if sd is None:
            # last resort: try to load ckpt as state_dict
            sd = ckpt if isinstance(ckpt, dict) else None

        if sd is None:
            print("Warning: could not auto-detect state_dict in checkpoint. Loading skipped.")
        else:
            # some saved state_dict keys have 'module.' or 'backbone.' prefixes; try to adapt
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
            try:
                model.load_state_dict(sd2, strict=False)
                print("Loaded state_dict into model (strict=False). Missing keys allowed.")
            except Exception as e:
                print("Warning: load_state_dict failed with:", e)
                # still try with strict False above; if that fails, continue (user may adapt)
    # Move to device and set eval
    model.to(device)
    model.eval()
    # Wrap to produce pooled feature vector: try to detect typical output shapes
    class FeatureWrapper(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base

        def forward(self, x):
            # attempt several common forward patterns
            out = None
            try:
                out = self.base(x)
            except Exception:
                # some models require different forward; try getattr
                if hasattr(self.base, 'forward_features'):
                    out = self.base.forward_features(x)
                elif hasattr(self.base, 'features'):
                    out = self.base.features(x)
                else:
                    out = self.base(x)
            # out might be (B, C), or (B, L, C) for patch tokens
            if out is None:
                raise RuntimeError("Backbone forward returned None; adapt load_backbone()")
            if out.ndim == 3:
                # (B, L, C) -> mean pool over L
                out = out.mean(dim=1)
            elif out.ndim == 4:
                # (B, C, H, W) -> global avg pool
                out = out.mean(dim=(2,3))
            # else assume (B,C)
            return out

    wrapped = FeatureWrapper(model)
    return wrapped

# -------------------------
# Dataset + feature extraction
# -------------------------
def build_dataloaders(data_dir, img_size=800, batch_size=64, workers=8):
    """
    Build PyTorch dataloaders for train and val folders that are structured as:
    train/class_x/*.jpg
    val/class_x/*.jpg
    """
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    # transforms: use resize + center crop + to tensor + normalize
    transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),  # slightly larger then center crop
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    train_ds = datasets.ImageFolder(root=train_dir, transform=transform)
    val_ds = datasets.ImageFolder(root=val_dir, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False,
                              num_workers=workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=workers, pin_memory=True)
    # Also return class_to_idx mapping and file lists
    return train_loader, val_loader, train_ds.classes, train_ds.samples, val_ds.samples

@torch.no_grad()
def extract_features(model, loader, device):
    """
    Extract features for all images from loader using model.
    Returns (features_np, labels_np, paths_list)
    """
    feats = []
    labels = []
    paths = []
    for batch in tqdm(loader, desc="Extracting features"):
        imgs, labs = batch
        # torchvision ImageFolder supplies samples in same order as loader
        # paths are not directly returned by loader; but dataset.samples stores (path,label)
        imgs = imgs.to(device)
        out = model(imgs)  # expected (B, C)
        if isinstance(out, tuple) or isinstance(out, list):
            out = out[0]
        out = out.detach().cpu()
        feats.append(out)
        labels.append(labs)
        # paths extraction: loader.dataset has .samples but loader yields in same order per epoch
    feats = torch.cat(feats, dim=0).numpy()
    labels = torch.cat(labels, dim=0).numpy()
    return feats, labels

# -------------------------
# k-NN evaluation (cosine)
# -------------------------
def knn_eval(train_feats, train_labels, val_feats, val_labels, k=20, use_faiss=False):
    """
    Do k-NN classification (majority vote) using cosine similarity.
    Returns accuracy and per-class accuracy.
    """
    # normalize features for cosine
    def l2_normalize(x):
        x = x.astype(np.float32)
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms==0] = 1.0
        return x / norms

    X_train = l2_normalize(train_feats)
    X_val = l2_normalize(val_feats)

    if use_faiss and _has_faiss:
        d = X_train.shape[1]
        index = faiss.IndexFlatIP(d)  # inner product on normalized vectors == cosine
        index.add(X_train.astype(np.float32))
        D, I = index.search(X_val.astype(np.float32), k)  # I shape (N, k)
    else:
        nbrs = NearestNeighbors(n_neighbors=k, metric='cosine').fit(X_train)
        # sklearn's metric='cosine' returns distances in [0,2]; we want nearest
        distances, indices = nbrs.kneighbors(X_val)
        I = indices  # (N,k)

    # majority vote
    preds = []
    for neigh_idx in I:
        neigh_labels = train_labels[neigh_idx]
        # majority vote; tie-breaker: smallest label
        vals, counts = np.unique(neigh_labels, return_counts=True)
        pred = vals[np.argmax(counts)]
        preds.append(pred)
    preds = np.array(preds)
    acc = (preds == val_labels).mean()
    # per-class acc
    classes = np.unique(val_labels)
    per_class = {}
    for c in classes:
        mask = (val_labels == c)
        per_class[c] = (preds[mask] == c).mean() if mask.sum() > 0 else 0.0
    return acc, per_class, preds

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=str, help="dataset root (with train/val subfolders)")
    parser.add_argument("--checkpoint", default=None, type=str, help="path to model checkpoint (.pth)")
    parser.add_argument("--model-type", default="vits16", type=str, help="model type hint (vits16, vitb16, resnet18)")
    parser.add_argument("--img-size", default=800, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--k", default=20, type=int)
    parser.add_argument("--use-faiss", action="store_true", help="use faiss if available")
    args = parser.parse_args()

    device = args.device
    print("Device:", device)
    # build dataloaders
    train_loader, val_loader, classes, train_samples, val_samples = build_dataloaders(
        args.data_dir, img_size=args.img_size, batch_size=args.batch_size, workers=args.workers
    )
    print(f"Found classes: {classes}")

    # load model
    model = load_backbone(args.checkpoint, model_type=args.model_type, device=device)

    # extract features
    print("Extract train features ...")
    # NOTE: we need dataset order to get consistent paths/labels; we re-create loaders w/ shuffle=False above
    train_feats, train_labels = extract_features(model, train_loader, device)
    print("Extract val features ...")
    val_feats, val_labels = extract_features(model, val_loader, device)

    print("Shapes:", train_feats.shape, train_labels.shape, val_feats.shape, val_labels.shape)

    # k-NN eval
    acc, per_class, preds = knn_eval(train_feats, train_labels, val_feats, val_labels, k=args.k, use_faiss=args.use_faiss)
    print(f"k-NN (k={args.k}) accuracy on val: {acc*100:.2f}%")
    # map numeric class -> name
    class_to_idx = {i: name for i, name in enumerate(classes)}
    per_class_named = {class_to_idx[k]: v for k, v in per_class.items()}
    print("Per-class accuracy:")
    for cname, v in per_class_named.items():
        print(f"  {cname}: {v*100:.2f}%")

    # classification report and confusion matrix
    print("\nClassification report (val):")
    print(classification_report(val_labels, preds, target_names=classes))
    print("Confusion matrix (rows true, cols predicted):")
    print(confusion_matrix(val_labels, preds))

if __name__ == "__main__":
    main()