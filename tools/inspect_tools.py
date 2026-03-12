from ultralytics import YOLO
y = YOLO('yolo11s.pt')
seq = list(y.model.model.children())
for i, m in enumerate(seq):
    print(i, type(m), getattr(m, "conv", None))
