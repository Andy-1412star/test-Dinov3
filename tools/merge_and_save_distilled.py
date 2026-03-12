import torch
from ultralytics import YOLO


DISTILLED = "/root/D810/ZWC/dinov3/data/checkpoints/dinov3_run_formal/eval_yolo/2_50/yolo11_backbone_distilled.pth"   
YOLO_INIT = "/root/D810/ZWC/dinov3/yolo11s.pt"                    
OUT_MERGED = "/root/D810/ZWC/dinov3/data/checkpoints/dinov3_run_formal/eval_yolo/2_50/yolo11s_distilled_merged.pt"  

y = YOLO(YOLO_INIT)         # returns wrapper with y.model = internal nn.Module

# 2) load distilled state
ck = torch.load(DISTILLED, map_location="cpu")
sd_distilled = ck.get("model", ck)

# 3) get current model state_dict and copy matching keys with same shape
y_sd = y.model.state_dict()
copied = 0
for k, v in sd_distilled.items():
    if k in y_sd:
        if v.shape == y_sd[k].shape:
            y_sd[k] = v
            copied += 1
        else:
            print(f"skip key (shape mismatch): {k} {v.shape} vs {y_sd[k].shape}")
    else:
        print(f"skip key (not found in y.model): {k}")

print(f"Copied {copied} keys from distilled into y.model")

# 4) load merged dict into y.model
y.model.load_state_dict(y_sd)

torch.save({"model": y.model.state_dict()}, OUT_MERGED)
print("Saved merged checkpoint to", OUT_MERGED)
