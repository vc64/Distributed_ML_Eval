import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


class NpyDataset(Dataset):
    # custom dataset class for loading dataset from .npy files
    def __init__(self, x_path, y_path):
        self.X = np.load(x_path, mmap_mode="r")
        self.y = np.load(y_path, mmap_mode="r")

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)
        y = torch.tensor(self.y[idx], dtype=torch.long)
        return x, y


def build_dataloader(
    x_path,
    y_path,
    batch_size,
    distributed = False,
    use_mmap = False,
    shuffle = True,
):
    # builds a dataset and then dataloader for the given x and y files, supporting distributed setting
    if use_mmap:
        dataset = NpyDataset(x_path, y_path)
    else:
        X = torch.from_numpy(np.load(x_path))
        y = torch.from_numpy(np.load(y_path))
        dataset = TensorDataset(X, y)

    if distributed:
        sampler = DistributedSampler(dataset, shuffle=shuffle)
    else:
        sampler = None

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(shuffle and sampler is None),  # cant shuffle if we have sampler
        sampler=sampler,
        num_workers=0,
        drop_last=distributed
    )
    return loader, sampler