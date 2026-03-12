# compare_teacher_and_yolo_ckpt.py
import torch

TEACHER_CKPT = "./data/checkpoints/dinov3_run_formal/eval_test/teacher_state_dict_53955.pth"
YOLO_CKPT = "./yolo_model/yolo11s.pt"


def load_sd(path):
    try:
        ckpt = torch.load(path, map_location='cpu')
        sd = ckpt.get('model', ckpt.get('state_dict', ckpt))
        if isinstance(sd, dict):
            sd = {k.replace('module.', ''): v for k, v in sd.items()}
            return sd
    except Exception:
        pass

    try:
        from ultralytics import YOLO
        model = YOLO(path)

        yolo_model = getattr(model, "model", None)
        if yolo_model is not None and hasattr(yolo_model, "state_dict"):
            sd = yolo_model.state_dict()
            sd = {k.replace('module.', ''): v for k, v in sd.items()}
            return sd
    except Exception:
        pass

    try:
        from ultralytics.nn.tasks import DetectionModel
        torch.serialization.add_safe_globals([DetectionModel])
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        sd = ckpt.get('model', ckpt.get('state_dict', ckpt))
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        return sd
    except Exception as e:
        raise RuntimeError("YiChang:" + repr(e))


sd_teacher = load_sd(TEACHER_CKPT)
sd_yolo = load_sd(YOLO_CKPT)

print("teacher keys sample:")
for i, (k, v) in enumerate(sd_teacher.items()):
    print(i, k, getattr(v, 'shape', type(v)))
    if i >= 40: break

print("\nyolo keys sample:")
for i, (k, v) in enumerate(sd_yolo.items()):
    print(i, k, getattr(v, 'shape', type(v)))
    if i >= 40: break

common = 0
for k, v in sd_yolo.items():
    if k in sd_teacher and getattr(sd_teacher[k], 'shape', None) == getattr(v, 'shape', None):
        common += 1
print(f"\n CanShuShu: {common}/{len(sd_yolo)}")
