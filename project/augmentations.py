import torch
import numpy as np
from typing import Callable


class Compose:
    def __init__(self, transforms: list):
        self.transforms = transforms

    def __call__(self, img):
        for transform in self.transforms:
            img = transform(img)
        return img


class RandomHorizontalFlip:
    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            if np.random.random() < self.p:
                img = np.fliplr(img).copy()
            return img
        elif isinstance(img, torch.Tensor):
            if torch.rand(1).item() < self.p:
                img = torch.flip(img, [-1])
            return img


class RandomRotation:
    def __init__(self, degrees: float = 15):
        self.degrees = degrees

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            angle = np.random.uniform(-self.degrees, self.degrees)
            from scipy import ndimage
            img = ndimage.rotate(img, angle, reshape=False, mode='nearest')
            return img
        return img


class ColorJitter:
    def __init__(self, brightness: float = 0.2, contrast: float = 0.2, saturation: float = 0.2):
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            brightness_factor = 1 + np.random.uniform(-self.brightness, self.brightness)
            img = np.clip(img * brightness_factor, 0, 1)

            contrast_factor = 1 + np.random.uniform(-self.contrast, self.contrast)
            mean = img.mean(axis=(0, 1), keepdims=True)
            img = np.clip((img - mean) * contrast_factor + mean, 0, 1)

            return img
        return img


class Normalize:
    def __init__(self, mean: list = [0.485, 0.456, 0.406], std: list = [0.229, 0.224, 0.225]):
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)

    def __call__(self, img):
        if isinstance(img, np.ndarray):
            img = (img - self.mean) / self.std
            return torch.from_numpy(img).permute(2, 0, 1).float()
        elif isinstance(img, torch.Tensor):
            mean = torch.tensor(self.mean).view(-1, 1, 1)
            std = torch.tensor(self.std).view(-1, 1, 1)
            return (img - mean) / std
        return img


class ToTensor:
    def __call__(self, img):
        if isinstance(img, np.ndarray):
            return torch.from_numpy(img).permute(2, 0, 1).float()
        return img


def get_train_transforms():
    return Compose([
        RandomHorizontalFlip(p=0.5),
        ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_val_transforms():
    return Compose([
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
