import os
from PIL import Image

from torch.utils.data import Dataset, DataLoader
from torchvision import datasets as tv_datasets, transforms


# ---------- CUB-200-2011 ----------

class CUBDataset(Dataset):
    def __init__(self, root_dir, is_train=True, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        image_file = os.path.join(root_dir, "images.txt")
        label_file = os.path.join(root_dir, "image_class_labels.txt")
        split_file = os.path.join(root_dir, "train_test_split.txt")

        with open(image_file, "r") as f:
            self.image_paths = [line.strip().split() for line in f.readlines()]
        with open(label_file, "r") as f:
            self.labels = [int(line.strip().split()[1]) - 1 for line in f.readlines()]
        with open(split_file, "r") as f:
            self.split = [int(line.strip().split()[1]) for line in f.readlines()]

        self.data = []
        for i, (_, path) in enumerate(self.image_paths):
            if (is_train and self.split[i] == 1) or (not is_train and self.split[i] == 0):
                full_path = os.path.join(root_dir, "images", path)
                self.data.append((full_path, self.labels[i]))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_cub200_loaders(batch_size: int = 64, root: str = "./CUB_200_2011"):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = CUBDataset(root, is_train=True, transform=train_transform)
    test_dataset = CUBDataset(root, is_train=False, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    num_classes = 200
    return train_loader, test_loader, num_classes


# ---------- Flowers-102 ----------

def get_flowers102_loaders(batch_size: int = 64, root: str = "./data"):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = tv_datasets.Flowers102(root=root, split="train", download=True, transform=train_transform)
    test_dataset = tv_datasets.Flowers102(root=root, split="test", download=True, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    num_classes = 102
    return train_loader, test_loader, num_classes


# ---------- Oxford-IIIT Pets ----------

def get_pets_loaders(batch_size: int = 64, root: str = "./data"):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = tv_datasets.OxfordIIITPet(root=root, split="trainval", download=True, transform=train_transform)
    test_dataset = tv_datasets.OxfordIIITPet(root=root, split="test", download=True, transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    num_classes = 37
    return train_loader, test_loader, num_classes


# ---------- unified entrypoint ----------

def get_dataloaders(dataset_name: str, batch_size: int, data_root: str):
    dataset_name = dataset_name.lower()
    if dataset_name == "cub200":
        return get_cub200_loaders(batch_size=batch_size, root="./CUB_200_2011")
    elif dataset_name == "flowers102":
        return get_flowers102_loaders(batch_size=batch_size, root=data_root)
    elif dataset_name == "pets":
        return get_pets_loaders(batch_size=batch_size, root=data_root)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
