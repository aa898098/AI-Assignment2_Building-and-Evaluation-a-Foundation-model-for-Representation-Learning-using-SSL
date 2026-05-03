from pathlib import Path

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset, DataLoader


DATA_DIR = Path("../data/cifar10")


class SimCLRDataset(Dataset):
    """
    For SimCLR training:
    one image -> two independently augmented views
    """

    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        image, _ = self.base_dataset[index]

        view_1 = self.transform(image)
        view_2 = self.transform(image)

        return view_1, view_2


def get_simclr_transform():
    return T.Compose([
        T.RandomResizedCrop(size=32, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([
            T.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
            )
        ], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010),
        ),
    ])


def get_eval_transform():
    return T.Compose([
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2023, 0.1994, 0.2010),
        ),
    ])


def build_simclr_loader(batch_size=128, num_workers=4):
    base_train_dataset = ImageFolder(
        root=DATA_DIR / "train",
        transform=None,
    )

    simclr_dataset = SimCLRDataset(
        base_dataset=base_train_dataset,
        transform=get_simclr_transform(),
    )

    return DataLoader(
        simclr_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )


def build_eval_loaders(batch_size=256, num_workers=4):
    train_dataset = ImageFolder(
        root=DATA_DIR / "train",
        transform=get_eval_transform(),
    )

    test_dataset = ImageFolder(
        root=DATA_DIR / "test",
        transform=get_eval_transform(),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def main():
    print("Data folder:", DATA_DIR.resolve())

    train_dataset = ImageFolder(root=DATA_DIR / "train")
    test_dataset = ImageFolder(root=DATA_DIR / "test")

    print("Train size:", len(train_dataset))
    print("Test size:", len(test_dataset))
    print("Classes:", train_dataset.classes)

    image, label = train_dataset[0]
    print("Original image size:", image.size)
    print("Label index:", label)
    print("Label name:", train_dataset.classes[label])

    simclr_loader = build_simclr_loader(batch_size=128, num_workers=4)
    view_1, view_2 = next(iter(simclr_loader))

    print("SimCLR view_1 batch:", view_1.shape)
    print("SimCLR view_2 batch:", view_2.shape)

    eval_train_loader, eval_test_loader = build_eval_loaders(
        batch_size=256,
        num_workers=4,
    )

    images, labels = next(iter(eval_train_loader))
    print("Eval train images:", images.shape)
    print("Eval train labels:", labels.shape)

    images, labels = next(iter(eval_test_loader))
    print("Eval test images:", images.shape)
    print("Eval test labels:", labels.shape)


if __name__ == "__main__":
    main()