# debug_model_forward.py
import torch
import yaml
from pathlib import Path

cfg = yaml.safe_load(open("/yangjf/D810/ZWC/dinov3/data/checkpoints/dinov3_run_new_data/config.yaml"))
# adapt the builder you used; here we reuse the script's builder function if available
# If you put the full script in the same folder you can import its build_vit_small_like
import sys

sys.path.insert(0, "/yangjf/D810/ZWC/dinov3")  # add dinov3 repo if exists
try:
    from tools.eval.dino_patch_retrieval import build_vit_small_like
except Exception as e:
    # try import from script location; fallback: import timm
    print("Could not import builder from script:", e)
    from tools.eval.dino_patch_retrieval import build_vit_small_like

device = "cpu"
model = build_vit_small_like(cfg, checkpoint_path="./models/dino35249/teacher_checkpoint.pth", device=device,
                             img_size_override=448)
print("MODEL OBJECT:", type(model))
base = getattr(model, "base", model)
print("BASE TYPE:", type(base))
print("SAMPLE ATTRS:", [a for a in dir(base) if not a.startswith("_") and a.isidentifier()][:80])

x = torch.randn(1, 3, 448, 448)
model.eval()
with torch.no_grad():
    try:
        out = None
        if hasattr(base, "forward_features"):
            out = base.forward_features(x)
            print("used base.forward_features")
        elif hasattr(base, "forward_backbone"):
            out = base.forward_backbone(x)
            print("used base.forward_backbone")
        else:
            out = base(x)
            print("used base(x)")
        print("OUT TYPE:", type(out))
        if isinstance(out, torch.Tensor):
            print("OUT SHAPE:", out.shape)
        else:
            # dict or tuple
            try:
                print("OUT keys/len:", out.keys() if hasattr(out, "keys") else len(out))
            except Exception as e:
                print("OUT repr:", repr(out)[:500])
    except Exception as e:
        print("FORWARD ERROR:", e)
