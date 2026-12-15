import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import SyntheticShapesDataset
from model import VisionNet


def train(epochs: int = 8, batch_size: int = 32, lr: float = 1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = SyntheticShapesDataset(n_samples=1200)
    train_len = int(0.8 * len(ds))
    train_ds, val_ds = random_split(ds, [train_len, len(ds) - train_len])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = VisionNet(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                preds = model(x.to(device)).argmax(dim=1).cpu()
                correct += (preds == y).sum().item()
                total += len(y)
        acc = correct / total
        print(f"Epoch {epoch:02d}/{epochs} | Val Accuracy: {acc:.2%}")
        if acc >= best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "checkpoints/visionnet_best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    train(epochs=args.epochs)
