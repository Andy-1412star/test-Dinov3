import torch

# 1. 加载你原始的 DINOv3 权重文件
input_path = "/yangjf/D810/ZWC/dinov3/models/dino35249/teacher_checkpoint.pth"  # 替换为你的真实路径
checkpoint = torch.load(input_path, map_location="cpu")

# 2. 提取真正的权重部分
# 报错提示 "teacher" 是多余的键，说明权重就在 checkpoint["teacher"] 里
if "teacher" in checkpoint:
    state_dict = checkpoint["teacher"]
    # 进一步处理：有些 DINO 官方代码保存的 key 会带有 "backbone." 前缀
    # 如果后续还报 Missing Key，可以取消下面三行的注释来移除前缀
    state_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items()}

    # 3. 保存为新的“纯权重”文件
    output_path = "/yangjf/D810/ZWC/dinov3/models/purified/pure_dinov3_weights.pth"
    torch.save(state_dict, output_path)
    print(f"转换成功！新权重已保存至: {output_path}")
else:
    print("未在文件中找到 'teacher' 键，请检查 checkpoint.keys()")