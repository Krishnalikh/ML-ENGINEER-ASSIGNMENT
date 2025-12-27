import numpy as np
from typing import Tuple, List
import os
from PIL import Image
import tempfile


def generate_synthetic_dataset(
    num_samples: int = 1000,
    image_size: Tuple[int, int] = (224, 224),
    num_classes: int = 10,
    save_to_disk: bool = True
) -> Tuple[List[str], List[int]]:
    image_paths = []
    labels = []

    temp_dir = tempfile.mkdtemp(prefix='synthetic_dataset_')

    for i in range(num_samples):
        if save_to_disk:
            img_array = np.random.randint(0, 255, (*image_size, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)

            img_path = os.path.join(temp_dir, f'image_{i:06d}.jpg')
            img.save(img_path, quality=85)
            image_paths.append(img_path)
        else:
            image_paths.append(f'synthetic_{i}.jpg')

        label = np.random.randint(0, num_classes)
        labels.append(label)

    print(f"Generated {num_samples} synthetic images in {temp_dir}")

    return image_paths, labels


def calculate_dataset_statistics(dataset) -> dict:
    print("Calculating dataset statistics...")

    all_pixels = []
    for idx in range(min(len(dataset), 1000)):
        img, _ = dataset[idx]
        all_pixels.append(img.numpy())

    all_pixels = np.concatenate(all_pixels, axis=0)

    mean = all_pixels.mean(axis=(1, 2))
    std = all_pixels.std(axis=(1, 2))

    stats = {
        'mean': mean.tolist(),
        'std': std.tolist(),
        'min': all_pixels.min(),
        'max': all_pixels.max()
    }

    print(f"Dataset statistics: {stats}")
    return stats
