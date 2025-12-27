import torch
from torch.utils.data import DataLoader
import queue
import threading
from typing import Optional, Iterator


class PrefetchDataLoader:
    def __init__(
        self,
        dataset,
        batch_size: int = 32,
        shuffle: bool = True,
        num_workers: int = 4,
        prefetch_factor: int = 2,
        pin_memory: bool = True,
        drop_last: bool = False
    ):
        self.dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=drop_last,
            persistent_workers=num_workers > 0
        )
        self.prefetch_factor = prefetch_factor
        self.prefetch_queue = None
        self.prefetch_thread = None
        self.stop_prefetch = threading.Event()

    def _prefetch_worker(self, dataloader_iter: Iterator):
        try:
            for batch in dataloader_iter:
                if self.stop_prefetch.is_set():
                    break
                self.prefetch_queue.put(batch)
            self.prefetch_queue.put(None)
        except Exception as e:
            self.prefetch_queue.put(e)

    def __iter__(self):
        self.stop_prefetch.clear()
        self.prefetch_queue = queue.Queue(maxsize=self.prefetch_factor)
        dataloader_iter = iter(self.dataloader)

        self.prefetch_thread = threading.Thread(
            target=self._prefetch_worker,
            args=(dataloader_iter,),
            daemon=True
        )
        self.prefetch_thread.start()

        while True:
            batch = self.prefetch_queue.get()
            if batch is None:
                break
            if isinstance(batch, Exception):
                raise batch
            yield batch

    def __len__(self):
        return len(self.dataloader)

    def shutdown(self):
        if self.prefetch_thread and self.prefetch_thread.is_alive():
            self.stop_prefetch.set()
            while not self.prefetch_queue.empty():
                try:
                    self.prefetch_queue.get_nowait()
                except queue.Empty:
                    break
            self.prefetch_thread.join(timeout=1.0)
