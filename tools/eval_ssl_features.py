# eval_ssl_features.py
import os, sys, yaml
from omegaconf import OmegaConf
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image
from torchvision import transforms, datasets

DATA_ROOT = "./data/images_single"   # contains train/ val/
TRAIN_ROOT = os.path.join(DATA_ROOT, "train")
VAL_ROOT   = os.path.join(DATA_ROOT, "val")
TEACHER_SD = "/root/D810/ZWC/dinov3/data/checkpoints/dinov3_run_formal/eval_test/teacher_state_dict_53955.pth"
BATCH = 64
NUM_WORKERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_FEATURE_DIR = "./features"  # will create files features/train.npz features/val.npz
# ------------------------------------------

def try_load_yaml_cfg(proot):
    # Try to load a config as an OmegaConf DictConfig (like training does)
    candidates = [
        os.path.join(proot, "config.yaml"),
        os.path.join(proot, "configs", "train", "config.yaml"),
        os.path.join(proot, "configs", "train.yaml"),
        os.path.join(proot, "config.yml"),
        os.path.join(proot, "config.yaml"),
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                # Use OmegaConf to load so we get a DictConfig with attribute access
                cfg = OmegaConf.load(p)
                print("Loaded OmegaConf config from", p)
                return cfg
            except Exception as e:
                print("Failed to load with OmegaConf:", p, e)
                # fallback to safe_load as a last resort
                try:
                    with open(p, "r") as f:
                        d = yaml.safe_load(f)
                    print("Loaded raw yaml fallback from", p)
                    return d
                except Exception as e2:
                    print("Also failed raw yaml fallback:", e2)
    return None


def build_model_backbone(device="cpu"):
    """
    Robust builder:
      1) try to use dinov3 repo's build_model if available (and supply an OmegaConf cfg if found)
      2) else fallback to timm vit_small_patch16_224 (if timm installed)
    """
    # 1) Try repo factory
    tried = []
    try:
        for modname in ("dinov3.models", "dinov3.model", "dinov3.networks"):
            try:
                mod = __import__(modname, fromlist=["build_model"])
                if hasattr(mod, "build_model"):
                    build_model = getattr(mod, "build_model")
                    # try to find a config.yaml near TEACHER_SD (use parents)
                    cfg = None
                    if TEACHER_SD and os.path.exists(TEACHER_SD):
                        sd_parent = os.path.dirname(os.path.dirname(TEACHER_SD))
                        cfg = try_load_yaml_cfg(sd_parent) or try_load_yaml_cfg(os.getcwd())
                    # If cfg is a plain dict from fallback, try to convert to OmegaConf DictConfig
                    if cfg is not None and not isinstance(cfg, type(OmegaConf.create({}))):
                        try:
                            cfg = OmegaConf.create(cfg)
                            print("Converted dict->OmegaConf DictConfig for build_model")
                        except Exception:
                            pass
                    print(f"Using repository build_model from {modname}, cfg found: {bool(cfg)}")
                    # Call build_model with cfg if it expects it, otherwise try no-arg
                    try:
                        if cfg is not None:
                            model = build_model(cfg)
                        else:
                            model = build_model()
                    except TypeError:
                        # try passing cfg.student if that's the expected sub-config
                        try:
                            model = build_model(cfg.get("student") if hasattr(cfg, "get") else None)
                        except Exception as e_inner:
                            raise
                    model.to(device)
                    model.eval()
                    return model
            except Exception as e:
                tried.append((modname, str(e)))
        if tried:
            print("Repo build_model attempts failed:", tried)
    except Exception as e:
        print("Error while trying repo build_model:", e)

    # 2) Fallback to timm if available
    try:
        import timm
        model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=0, global_pool='avg')
        model.to(device)
        model.eval()
        print("Fallback: created timm vit_small_patch16_224 backbone")
        return model
    except Exception as e:
        print("timm fallback failed:", e)
        raise RuntimeError("No valid model builder found. Please adapt build_model_backbone() to your repo.") from e

def load_teacher_into_model(model, teacher_sd_path):
    sd = torch.load(teacher_sd_path, map_location="cpu")
    # if nested, unwrap
    if isinstance(sd, dict) and ("model" in sd or "state_dict" in sd or "teacher" in sd):
        # prefer teacher -> model -> state_dict
        if "teacher" in sd:
            teacher_obj = sd["teacher"]
            if isinstance(teacher_obj, dict) and ("model" in teacher_obj or "state_dict" in teacher_obj):
                sd = teacher_obj.get("model", teacher_obj.get("state_dict"))
            else:
                sd = teacher_obj
        else:
            sd = sd.get("model", sd.get("state_dict", sd))
    # normalize keys (strip common prefixes)
    new_sd = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("teacher."):
            nk = nk[len("teacher."):]
        if nk.startswith("backbone."):
            nk = nk[len("backbone."):]
        new_sd[nk] = v
    # Attempt to load into model (may be partial; use strict=False)
    try:
        res = model.load_state_dict(new_sd, strict=False)
        print("Loaded teacher state_dict into model; missing_keys:", len(res.missing_keys), "unexpected_keys:", len(res.unexpected_keys))
    except Exception as e:
        print("Warning: loading state_dict failed with error:", e)
        # as last resort try to load keys that match exactly
        # Build filtered dict of keys present in model.state_dict()
        model_keys = set(model.state_dict().keys())
        filtered = {k: v for k, v in new_sd.items() if k in model_keys}
        res = model.load_state_dict(filtered, strict=False)
        print("Loaded filtered keys; missing_keys:", len(res.missing_keys), "unexpected_keys:", len(res.unexpected_keys))
    return model

# ---- transforms and extraction (unchanged) ----
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
])

def extract_features(model, root, out_npz):
    ds = datasets.ImageFolder(root, transform=transform)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    features = []
    labels = []
    with torch.no_grad():
        for imgs, labs in tqdm(loader, desc=f"Extract {root}"):
            imgs = imgs.to(DEVICE)
            feat = model(imgs)
            feat = feat.detach().cpu().numpy()
            features.append(feat)
            labels.append(labs.numpy())
    features = np.concatenate(features, 0)
    labels = np.concatenate(labels, 0)
    np.savez_compressed(out_npz, features=features, labels=labels)
    print("Saved", out_npz, "shape", features.shape)
    return features, labels

def main():
    model = build_model_backbone(DEVICE)
    load_teacher_into_model(model, TEACHER_SD)
    os.makedirs(OUT_FEATURE_DIR, exist_ok=True)
    train_npz = os.path.join(OUT_FEATURE_DIR, "train.npz")
    val_npz   = os.path.join(OUT_FEATURE_DIR, "val.npz")
    extract_features(model, TRAIN_ROOT, train_npz)
    extract_features(model, VAL_ROOT, val_npz)

if __name__ == "__main__":
    main()
