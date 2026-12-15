import torch
from dataset import SyntheticShapesDataset
from model import VisionNet

LABELS = ["Circle", "Square", "DiagonalCross"]

if __name__ == "__main__":
    model = VisionNet(num_classes=3)
    model.load_state_dict(torch.load("checkpoints/visionnet_best.pt", map_location="cpu"))
    model.eval()

    sample_ds = SyntheticShapesDataset(n_samples=5, seed=999)
    with torch.no_grad():
        for i in range(5):
            img, true_lbl = sample_ds[i]
            logits = model(img.unsqueeze(0))
            pred_idx = int(logits.argmax(dim=1).item())
            print(f"Sample {i}: True={LABELS[true_lbl]} | Predicted={LABELS[pred_idx]}")
