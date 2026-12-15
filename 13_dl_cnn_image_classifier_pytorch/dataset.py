import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticShapesDataset(Dataset):
    """Generates 32x32 RGB images across 3 classes: 0=Circle, 1=Square, 2=DiagonalCross."""

    def __init__(self, n_samples: int = 900, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.images = np.zeros((n_samples, 3, 32, 32), dtype=np.float32)
        self.labels = rng.integers(0, 3, size=n_samples)

        yy, xx = np.mgrid[0:32, 0:32]
        for i, lbl in enumerate(self.labels):
            bg = rng.uniform(0.0, 0.15, size=(3, 32, 32)).astype(np.float32)
            color = rng.uniform(0.6, 1.0, size=3).astype(np.float32)
            cx, cy = rng.integers(11, 21), rng.integers(11, 21)
            mask = np.zeros((32, 32), dtype=bool)
            if lbl == 0:
                mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= rng.integers(25, 64)
            elif lbl == 1:
                r = rng.integers(5, 9)
                mask = (np.abs(xx - cx) <= r) & (np.abs(yy - cy) <= r)
            else:
                mask = (np.abs((xx - cx) - (yy - cy)) <= 1) | (np.abs((xx - cx) + (yy - cy)) <= 1)
            for c in range(3):
                bg[c, mask] = color[c]
            self.images[i] = np.clip(bg + rng.normal(0, 0.03, size=(3, 32, 32)).astype(np.float32), 0.0, 1.0)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return torch.from_numpy(self.images[idx]), torch.tensor(self.labels[idx], dtype=torch.long)
