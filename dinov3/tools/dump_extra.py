# tools/dump_extra.py

from dinov3.data.datasets import ImageNet   # 如果你自己写了 Dataset，也换成你的类

# 你的数据集根路径，例如：
# /mnt/data/my_crop_dataset
ROOT = "/root/D810/ZWC/dinov3/data/images_single/"

# extra 文件输出目录，会生成若干 .npy 文件
EXTRA = "/root/D810/ZWC/dinov3/data/images_single/extra_dir"

def main():
    # ImageNet.Split = ["train", "val"]，如果你自定义 dataset，也会有类似的 split
    for split in ImageNet.Split:
        print(f"Processing split: {split}")
        dataset = ImageNet(split=split, root=ROOT, extra=EXTRA)
        dataset.dump_extra()
    print("Done!")

if __name__ == "__main__":
    main()
