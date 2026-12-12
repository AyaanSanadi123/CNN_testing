import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def main() -> None:
    # 1. Select device (GPU if available, otherwise CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Transforms: converts PIL image (H, W) in [0, 255] to float32 tensor (1, H, W) in [0.0, 1.0]
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    batch_size = 64
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Define CNN Architecture (NCHW layout: Batch, Channels, Height, Width)
    class MNISTConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Block 1: (N, 1, 28, 28) -> (N, 32, 28, 28) -> (N, 32, 14, 14)
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

            # Block 2: (N, 32, 14, 14) -> (N, 64, 14, 14) -> (N, 64, 7, 7)
            self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

            # Classification Head: 64 channels * 7 * 7 spatial size = 3136 features
            self.fc1 = nn.Linear(64 * 7 * 7, 128)
            self.dropout = nn.Dropout(p=0.25)
            # Raw logits (CrossEntropyLoss applies log_softmax + nll_loss internally)
            self.fc2 = nn.Linear(128, 10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.pool1(F.relu(self.conv1(x)))
            x = self.pool2(F.relu(self.conv2(x)))
            x = torch.flatten(x, start_dim=1)
            x = F.relu(self.fc1(x))
            x = self.dropout(x)
            return self.fc2(x)

    model = MNISTConvNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 4. Training & Evaluation Loop
    epochs = 5
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()          # Clear gradients from previous step
            logits = model(images)         # Forward pass: (N, 10)
            loss = criterion(logits, labels)
            loss.backward()                # Backpropagate gradients
            optimizer.step()               # Update parameters

            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        train_loss = running_loss / total_train
        train_acc = correct_train / total_train

        # Validation / Test pass
        model.eval()
        test_loss = 0.0
        correct_test = 0
        total_test = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                logits = model(images)
                loss = criterion(logits, labels)

                test_loss += loss.item() * images.size(0)
                preds = logits.argmax(dim=1)
                correct_test += (preds == labels).sum().item()
                total_test += labels.size(0)

        avg_test_loss = test_loss / total_test
        test_acc = correct_test / total_test

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc * 100:.2f}% | "
            f"Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc * 100:.2f}%"
        )


if __name__ == "__main__":
    main()