import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Optional, Callable, Tuple, List
import threading
from PIL import Image
import io


class CachedImageDataset(Dataset):
    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        transform: Optional[Callable] = None,
        cache_size: int = 1000,
        image_size: Tuple[int, int] = (224, 224),
        preload: bool = False
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.image_size = image_size
        self.cache_size = cache_size
        self.cache = {}
        self.cache_lock = threading.Lock()
        self.access_count = {}

        if preload and len(image_paths) <= cache_size:
            self._preload_data()

    def _preload_data(self):
        print(f"Preloading {len(self.image_paths)} images into cache...")
        for idx in range(len(self.image_paths)):
            self._load_image(idx)

    def _load_image(self, idx: int) -> np.ndarray:
        with self.cache_lock:
            if idx in self.cache:
                self.access_count[idx] = self.access_count.get(idx, 0) + 1
                return self.cache[idx]

        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            img = img.resize(self.image_size, Image.BILINEAR)
            img_array = np.array(img, dtype=np.float32) / 255.0
        except Exception as e:
            print(f"Error loading {self.image_paths[idx]}: {e}")
            img_array = np.zeros((*self.image_size, 3), dtype=np.float32)

        with self.cache_lock:
            if len(self.cache) >= self.cache_size:
                lru_idx = min(self.access_count, key=self.access_count.get)
                del self.cache[lru_idx]
                del self.access_count[lru_idx]

            self.cache[idx] = img_array
            self.access_count[idx] = 1

        return img_array

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = self._load_image(idx)
        label = self.labels[idx]

        if self.transform:
            img = self.transform(img)
        else:
            img = torch.from_numpy(img).permute(2, 0, 1)

        return img, label

    def clear_cache(self):
        with self.cache_lock:
            self.cache.clear()
            self.access_count.clear()
