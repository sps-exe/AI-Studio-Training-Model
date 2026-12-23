import torch
from torchvision import transforms
from torchvision.datasets import CIFAR10

TRAIN_PER_CLASS = 1000
VAL_PER_CLASS = 500

augment_one = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4, padding_mode='reflect'),
])


def split_indices(labels, train_per_class=TRAIN_PER_CLASS, val_per_class=VAL_PER_CLASS):
    """Pick the same number of pictures from every class, with no picture in both sets."""
    rng = torch.Generator().manual_seed(0)
    train, val = [], []
    for label in labels.unique():
        members = (labels == label).nonzero().flatten()
        members = members[torch.randperm(len(members), generator=rng)]
        train.append(members[:train_per_class])
        val.append(members[train_per_class:train_per_class + val_per_class])
    return torch.cat(train), torch.cat(val)


def as_tensors(dataset):
    return torch.from_numpy(dataset.data).permute(0, 3, 1, 2), torch.tensor(dataset.targets)


def load_data(root):
    """Training and validation come from CIFAR-10's training file, test is its own test file."""
    images, labels = as_tensors(CIFAR10(root, train=True, download=True))
    train, val = split_indices(labels)
    return {
        'train': (images[train], labels[train]),
        'val': (images[val], labels[val]),
        'test': as_tensors(CIFAR10(root, train=False, download=True)),
    }


def to_input(images):
    """0..255 pixels to -1..1. Fixed numbers, so nothing is learned from the validation or test sets."""
    return images.float() / 127.5 - 1


def augment(images):
    return torch.stack([augment_one(image) for image in images])
