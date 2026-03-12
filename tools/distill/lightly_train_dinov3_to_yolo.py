import lightly_train

if __name__ == "__main__":
    lightly_train.train(
        out="./models/dinov3_to_yolo",          # 输出目录
        data="./data/image_single/train",   # 你的无标签数据集路径
        model="ultralytics/yolo12s.pt",      # 目标 YOLO 模型 (学生)
        method="distillation",             # 指定使用蒸馏方法
        method_args={
            "teacher": "dinov3/vits16",    # DINOv3 教师模型
            # 如果你有训练好的 DINOv3 权重，可以通过 teacher_weights 指定
            "teacher_weights": "./models/dino35249/teacher_checkpoint.pth"
        },
        epochs=200,                        # 蒸馏轮数
        batch_size=64,
        precision="16-mixed"               # 推荐开启混合精度
    )