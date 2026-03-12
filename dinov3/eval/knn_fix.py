import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# 导入 DINOv3 内部组件
from dinov3.configs import setup_config
from dinov3.train.ssl_meta_arch import SSLMetaArch


# 1. 模拟分布式环境初始化（解决 setup_config 中的 AssertionError）
def init_dummy_distributed():
    if not dist.is_initialized():
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12355'
        # 单机单卡模式
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        print("✅ Dummy distributed environment initialized.")


class EasyKnnEvaluator:
    def __init__(self, config_path, checkpoint_path, device="cuda"):
        init_dummy_distributed()
        self.device = torch.device(device)

        # 配置模拟参数
        class Args:
            config_file = config_path
            opts = []
            output_dir = "/yangjf/D810/ZWC/dinov3/tmp_eval"

        # 确保临时输出目录存在
        os.makedirs(Args.output_dir, exist_ok=True)

        print(f"Loading config from: {config_path}")
        self.cfg = setup_config(Args(), strict_cfg=False)

        print("Initializing SSLMetaArch (on meta device)...")
        # 2. 先在 meta device 上创建结构（DINOv3 默认行为）
        with torch.device("meta"):
            self.model = SSLMetaArch(self.cfg)

        # 3. 实例化模型（解决 NotImplementedError: Cannot copy out of meta tensor）
        print("Materializing model from meta to real device...")
        self.model.to_empty(device=self.device)

        print(f"Loading weights from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # 4. 加载权重到 Teacher 网络 (model_ema)
        # 使用 assign=True 确保将 Tensor 正确注入刚刚 to_empty 的空间
        state_dict = checkpoint["teacher"] if "teacher" in checkpoint else checkpoint
        msg = self.model.model_ema.load_state_dict(state_dict, strict=False, assign=True)
        print(f"Teacher weights loaded: {msg}")

        # 5. 手动设置 eval 模式（绕过 SSLMetaArch.train 参数报错）
        for m in self.model.modules():
            nn.Module.train(m, False)
        if hasattr(self.model, "model_ema"):
            for m in self.model.model_ema.modules():
                nn.Module.train(m, False)
        print("✅ Model set to evaluation mode.")

    def get_data_loader(self, data_dir, batch_size=64):
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        dataset = datasets.ImageFolder(data_dir, transform=transform)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
        return loader

    @torch.no_grad()
    def extract_features(self, loader):
        features_list = []
        labels_list = []

        # 核心：使用 Teacher 的 backbone 提取特征
        # DINOv3 的 SSLMetaArch 结构：model_ema -> backbone
        backbone = self.model.model_ema.backbone

        for imgs, labels in tqdm(loader, desc="Extracting Features"):
            imgs = imgs.to(self.device)
            # 提取特征
            features = backbone(imgs)

            # 如果输出是 list (Vit 输出通常包含多层)，取最后一层
            if isinstance(features, (list, tuple)):
                features = features[-1]

            # L2 归一化是 k-NN 的关键
            features = F.normalize(features, dim=-1)

            features_list.append(features.cpu())
            labels_list.append(labels)

        return torch.cat(features_list), torch.cat(labels_list)

    def run_knn(self, train_f, train_l, val_f, val_l, k=20, T=0.07):
        print(f"🚀 Running k-NN (k={k}, T={T})...")
        train_f, train_l = train_f.to(self.device), train_l.to(self.device)
        val_f, val_l = val_f.to(self.device), val_l.to(self.device)

        # 计算相似度
        sim_matrix = torch.mm(val_f, train_f.t())
        probs, indices = sim_matrix.topk(k, dim=1)

        # 投票机制
        knn_labels = torch.gather(train_l.expand(val_f.size(0), -1), 1, indices)
        num_classes = int(train_l.max().item() + 1)
        weights = torch.exp(probs / T)

        one_hot_labels = torch.zeros(val_f.size(0) * k, num_classes, device=self.device)
        one_hot_labels.scatter_(1, knn_labels.view(-1, 1), 1)

        weighted_probs = (one_hot_labels.view(val_f.size(0), k, -1) * weights.unsqueeze(-1)).sum(1)
        predictions = weighted_probs.argmax(1)

        acc = (predictions == val_l).float().mean().item() * 100
        return acc


if __name__ == "__main__":
    # === 路径配置 ===
    CONFIG_PATH = "/yangjf/D810/ZWC/dinov3/data/checkpoints/dinov3_run_new_data/config.yaml"
    CHECKPOINT_PATH = "/yangjf/D810/ZWC/dinov3/data/checkpoints/dinov3_run_new_data/eval/training_101049/teacher_checkpoint.pth"
    TRAIN_DATA = "/yangjf/D810/ZWC/dinov3/data/image_single/train_data2"
    VAL_DATA = "/yangjf/D810/ZWC/dinov3/data/image_single/val_data"

    # === 执行流程 ===
    evaluator = EasyKnnEvaluator(CONFIG_PATH, CHECKPOINT_PATH)

    print("\n1/2: Extracting Train Features...")
    train_loader = evaluator.get_data_loader(TRAIN_DATA)
    train_f, train_l = evaluator.extract_features(train_loader)

    print("\n2/2: Extracting Val Features...")
    val_loader = evaluator.get_data_loader(VAL_DATA)
    val_f, val_l = evaluator.extract_features(val_loader)

    # 打印标签分布情况（调试用）
    print(f"DEBUG: Train Labels Unique: {torch.unique(train_l)}")

    accuracy = evaluator.run_knn(train_f, train_l, val_f, val_l, k=20)

    print("\n" + "=" * 40)
    print(f"✨ k-NN Top-1 Accuracy: {accuracy:.2f}%")
    print("=" * 40)