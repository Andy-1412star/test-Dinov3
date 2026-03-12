# dinov3/dinov3/data/datasets/simple_folder.py
import os
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

class ImageFolderDataset(Dataset):
    """
    Minimal ImageFolder-like dataset compatible with loaders._parse_dataset_str
    Accepts kwargs: root (required) and optional split (e.g. 'TRAIN' or 'train').
    It also accepts transform/target_transform/transforms kwargs used by train loader.
    Returns (image, -1) because this is unlabeled (self-supervised).
    """
    def __init__(self, *, transform=None, target_transform=None, transforms=None, root=None, split=None, **kwargs):
        if root is None:
            raise ValueError("ImageFolderDataset requires root argument")
        self.transform = transform
        self.target_transform = target_transform
        self.transforms = transforms

        # If root points at a dataset root that contains train/val splits, and split is provided,
        # prefer root/split; otherwise assume root already points to the desired folder.
        if split is not None:
            # support enum-like split values: 'TRAIN' -> 'train'
            split_dir = str(split).lower()
            # if the user passed an enum like ImageNet.Split.TRAIN whose .value is 'train', handle that
            try:
                # if split has .value attribute (enum), use it
                split_dir = getattr(split, "value", split_dir)
            except Exception:
                pass
            candidate = os.path.join(root, split_dir)
            if os.path.isdir(candidate):
                root = candidate

        self.root = root
        # find classes (subfolders)
        classes = [d for d in sorted(os.listdir(self.root)) if os.path.isdir(os.path.join(self.root, d))]
        # if there are class subfolders, list files inside them; otherwise list files directly under root
        samples = []
        if classes:
            for cls in classes:
                cls_dir = os.path.join(self.root, cls)
                for fname in sorted(os.listdir(cls_dir)):
                    if fname.lower().endswith(IMG_EXTS):
                        samples.append(os.path.join(cls_dir, fname))
        else:
            for fname in sorted(os.listdir(self.root)):
                if fname.lower().endswith(IMG_EXTS):
                    samples.append(os.path.join(self.root, fname))

        if len(samples) == 0:
            raise RuntimeError(f"No images found in {self.root}")

        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"can not read image for sample {idx}: {path}") from e

        # Apply transforms if provided (some repos expect one of transform/transforms)
        if self.transforms is not None:
            img = self.transforms(img)
        elif self.transform is not None:
            img = self.transform(img)

        # Return image and dummy label (self-supervised)
        label = -1
        if self.target_transform is not None:
            label = self.target_transform(label)
        return img, label
