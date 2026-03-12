import torch

# 1. 加载你之前提取出来的纯权重
input_path = "/yangjf/D810/ZWC/dinov3/models/purified/pure_dinov3_weights.pth"
state_dict = torch.load(input_path, map_location="cpu")

# 2. 清理多余的 head
keys_to_remove = [k for k in state_dict.keys() if "head" in k]
for k in keys_to_remove:
    del state_dict[k]

# 3. 动态获取维度
embed_dim = state_dict["patch_embed.proj.weight"].shape[0]
# 动态获取 QKV 的输出维度 (应该是 1152)
qkv_dim = state_dict["blocks.0.attn.qkv.weight"].shape[0]

# 4. 补全 storage_tokens
if "storage_tokens" not in state_dict:
    state_dict["storage_tokens"] = torch.zeros(1, 4, embed_dim)

# 5. 【修复点】补全 bias_mask，形状对齐为 1D tensor (长度 1152)
for i in range(12):
    mask_key = f"blocks.{i}.attn.qkv.bias_mask"
    if mask_key not in state_dict:
        # 使用 zeros 占位，数据类型对齐为 bool
        state_dict[mask_key] = torch.zeros(qkv_dim, dtype=torch.bool)

# 6. 保存最终对齐的权重
output_path = "/yangjf/D810/ZWC/dinov3/models/purified/aligned_dinov3_weights.pth"
torch.save(state_dict, output_path)
print(f"形状对齐完成！请使用: {output_path}")