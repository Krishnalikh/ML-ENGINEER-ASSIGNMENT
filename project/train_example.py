import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from dataset import CachedImageDataset
from dataloader import PrefetchDataLoader
from augmentations import get_train_transforms, get_val_transforms
from utils import generate_synthetic_dataset
import time


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def train_epoch(model, dataloader, criterion, optimizer, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    epoch_start = time.time()

    for batch_idx, (images, labels) in enumerate(dataloader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        with autocast(enabled=torch.cuda.is_available()):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        if batch_idx % 10 == 0:
            print(f'Epoch: {epoch} [{batch_idx}/{len(dataloader)}] '
                  f'Loss: {loss.item():.4f} '
                  f'Acc: {100.*correct/total:.2f}%')

    epoch_time = time.time() - epoch_start
    avg_loss = running_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy, epoch_time


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = running_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy


def train_model(
    num_epochs: int = 10,
    batch_size: int = 64,
    num_workers: int = 4,
    learning_rate: float = 0.001
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")

    train_paths, train_labels = generate_synthetic_dataset(num_samples=2000, image_size=(224, 224))
    val_paths, val_labels = generate_synthetic_dataset(num_samples=400, image_size=(224, 224))

    train_dataset = CachedImageDataset(
        image_paths=train_paths,
        labels=train_labels,
        transform=get_train_transforms(),
        cache_size=1000,
        image_size=(224, 224)
    )

    val_dataset = CachedImageDataset(
        image_paths=val_paths,
        labels=val_labels,
        transform=get_val_transforms(),
        cache_size=400,
        image_size=(224, 224),
        preload=True
    )

    train_loader = PrefetchDataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        prefetch_factor=4,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = PrefetchDataLoader(
        dataset=val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        prefetch_factor=2,
        pin_memory=torch.cuda.is_available()
    )

    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scaler = GradScaler(enabled=torch.cuda.is_available())

    print("Starting training...\n")

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc, epoch_time = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )

        val_loss, val_acc = validate(model, val_loader, criterion, device)

        print(f'\nEpoch {epoch}/{num_epochs} Summary:')
        print(f'  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
        print(f'  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%')
        print(f'  Epoch Time: {epoch_time:.2f}s\n')
        print('-' * 80)

    print("Training completed!")

    train_loader.shutdown()
    val_loader.shutdown()

    return model


if __name__ == '__main__':
    model = train_model(
        num_epochs=5,
        batch_size=64,
        num_workers=4,
        learning_rate=0.001
    )
