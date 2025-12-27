import time
import torch
import numpy as np
import psutil
import os
from typing import Dict, List
from dataset import CachedImageDataset
from dataloader import PrefetchDataLoader
from augmentations import get_train_transforms
from utils import generate_synthetic_dataset


class BenchmarkResults:
    def __init__(self):
        self.throughput_samples_per_sec = 0
        self.throughput_batches_per_sec = 0
        self.avg_batch_time = 0
        self.total_time = 0
        self.memory_usage_mb = 0
        self.peak_memory_mb = 0

    def __repr__(self):
        return (
            f"\n{'='*60}\n"
            f"Benchmark Results:\n"
            f"{'='*60}\n"
            f"Throughput: {self.throughput_samples_per_sec:.2f} samples/sec\n"
            f"Throughput: {self.throughput_batches_per_sec:.2f} batches/sec\n"
            f"Avg Batch Time: {self.avg_batch_time*1000:.2f} ms\n"
            f"Total Time: {self.total_time:.2f} sec\n"
            f"Memory Usage: {self.memory_usage_mb:.2f} MB\n"
            f"Peak Memory: {self.peak_memory_mb:.2f} MB\n"
            f"{'='*60}\n"
        )


def benchmark_dataloader(
    dataloader,
    num_epochs: int = 3,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> BenchmarkResults:
    results = BenchmarkResults()
    process = psutil.Process(os.getpid())

    initial_memory = process.memory_info().rss / 1024 / 1024
    peak_memory = initial_memory

    batch_times = []
    total_batches = 0
    total_samples = 0

    print(f"\nRunning benchmark on {device}...")
    print(f"Number of epochs: {num_epochs}")
    print(f"Initial memory: {initial_memory:.2f} MB\n")

    start_time = time.time()

    for epoch in range(num_epochs):
        epoch_start = time.time()

        for batch_idx, (images, labels) in enumerate(dataloader):
            batch_start = time.time()

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            dummy_output = images.sum()

            batch_time = time.time() - batch_start
            batch_times.append(batch_time)

            current_memory = process.memory_info().rss / 1024 / 1024
            peak_memory = max(peak_memory, current_memory)

            total_batches += 1
            total_samples += images.size(0)

            if batch_idx % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{batch_idx}/{len(dataloader)}] "
                      f"Time: {batch_time*1000:.2f}ms Memory: {current_memory:.2f}MB")

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1} completed in {epoch_time:.2f}s\n")

    total_time = time.time() - start_time

    results.total_time = total_time
    results.throughput_samples_per_sec = total_samples / total_time
    results.throughput_batches_per_sec = total_batches / total_time
    results.avg_batch_time = np.mean(batch_times)
    results.memory_usage_mb = process.memory_info().rss / 1024 / 1024
    results.peak_memory_mb = peak_memory

    return results


def compare_configurations() -> Dict[str, BenchmarkResults]:
    print("\n" + "="*60)
    print("Starting Comprehensive Benchmark Comparison")
    print("="*60)

    image_paths, labels = generate_synthetic_dataset(num_samples=1000, image_size=(224, 224))

    configurations = {
        'baseline': {
            'num_workers': 0,
            'prefetch_factor': 2,
            'cache_size': 0,
            'batch_size': 32
        },
        'multi_worker': {
            'num_workers': 4,
            'prefetch_factor': 2,
            'cache_size': 0,
            'batch_size': 32
        },
        'with_cache': {
            'num_workers': 4,
            'prefetch_factor': 2,
            'cache_size': 500,
            'batch_size': 32
        },
        'optimized': {
            'num_workers': 4,
            'prefetch_factor': 4,
            'cache_size': 1000,
            'batch_size': 64
        }
    }

    results = {}

    for config_name, config in configurations.items():
        print(f"\n{'='*60}")
        print(f"Testing Configuration: {config_name.upper()}")
        print(f"{'='*60}")
        print(f"Config: {config}")

        dataset = CachedImageDataset(
            image_paths=image_paths,
            labels=labels,
            transform=get_train_transforms(),
            cache_size=config['cache_size'],
            image_size=(224, 224)
        )

        dataloader = PrefetchDataLoader(
            dataset=dataset,
            batch_size=config['batch_size'],
            shuffle=True,
            num_workers=config['num_workers'],
            prefetch_factor=config['prefetch_factor'],
            pin_memory=torch.cuda.is_available()
        )

        result = benchmark_dataloader(dataloader, num_epochs=2)
        results[config_name] = result
        print(result)

        dataloader.shutdown()
        dataset.clear_cache()

    print("\n" + "="*60)
    print("Benchmark Comparison Summary")
    print("="*60)
    for config_name, result in results.items():
        print(f"\n{config_name.upper()}:")
        print(f"  Throughput: {result.throughput_samples_per_sec:.2f} samples/sec")
        print(f"  Avg Batch Time: {result.avg_batch_time*1000:.2f} ms")
        print(f"  Peak Memory: {result.peak_memory_mb:.2f} MB")

    return results


if __name__ == '__main__':
    results = compare_configurations()
