# import itertools
# import time
# from pathlib import Path

# import numpy as np
# import pandas as pd
# import torch
# import torch.nn as nn
# from sklearn.metrics import accuracy_score, f1_score
# from sklearn.model_selection import train_test_split
# from torch.utils.data import DataLoader, TensorDataset

# from models import LogisticRegression, MLP
# from load_data_util import build_dataloader

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# def set_seed(seed: int = 12390):
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)

# # class LogisticRegression(nn.Module):
# #     def __init__(self, in_features: int = 54, num_classes: int = 7):
# #         super().__init__()
# #         self.linear = nn.Linear(in_features, num_classes)

# #     def forward(self, x):
# #         return self.linear(x)

# # class SimpleMLP(nn.Module):
# #     def __init__(self, in_features: int = 54, hidden_dims=(128, 64), num_classes: int = 7):
# #         super().__init__()
# #         layers = []
# #         prev = in_features
# #         for h in hidden_dims:
# #             layers.append(nn.Linear(prev, h))
# #             layers.append(nn.LayerNorm(h))  # Safe across any DDP per-node batch size
# #             layers.append(nn.ReLU())
# #             prev = h
# #         layers.append(nn.Linear(prev, num_classes))
# #         self.net = nn.Sequential(*layers)

# #     def forward(self, x):
# #         return self.net(x)

# @torch.no_grad()
# def evaluate(model, loader, loss_fn):
#     model.eval()
#     total_loss = 0.0
#     preds, targets = [], []
#     for x_batch, y_batch in loader:
#         x_batch = x_batch.to(device, non_blocking=(device.type == "cuda"))
#         y_batch = y_batch.to(device, non_blocking=(device.type == "cuda"))
#         logits = model(x_batch)
#         total_loss += loss_fn(logits, y_batch).item() * len(y_batch)
#         preds.append(logits.argmax(dim=1).cpu().numpy())
#         targets.append(y_batch.cpu().numpy())

#     y_pred = np.concatenate(preds)
#     y_true = np.concatenate(targets)
#     return {
#         "val_loss": total_loss / len(y_true),
#         "val_acc": accuracy_score(y_true, y_pred),
#         "val_macro_f1": f1_score(y_true, y_pred, average="macro"),
#     }


# def run_trial(model_type, cfg, train_ds, val_ds):
#     set_seed(12390)
#     use_cuda = device.type == "cuda"
#     train_loader = DataLoader(
#         train_ds, 
#         batch_size=cfg["batch_size"], 
#         shuffle=True, 
#         num_workers=0, 
#         pin_memory=use_cuda
#     )
#     val_loader = DataLoader(
#         val_ds,
#         batch_size=2048, 
#         shuffle=False, 
#         num_workers=0,
#         pin_memory=use_cuda
#     )

#     if model_type == "logreg":
#         model = LogisticRegression()
#     elif model_type == "mlp":
#         model = MLP(hidden_dims=cfg["hidden_dims"])

#     model = model.to(device)

#     loss_fn = nn.CrossEntropyLoss()
#     optim = torch.optim.Adam(
#         model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
#     )

#     if device.type == "cuda":
#         torch.cuda.synchronize()
#     t0 = time.perf_counter()

#     for _ in range(cfg["epochs"]):
#         model.train()
#         for x_batch, y_batch in train_loader:
#             x_batch = x_batch.to(device, non_blocking=use_cuda)
#             y_batch = y_batch.to(device, non_blocking=use_cuda)
#             optim.zero_grad(set_to_none=True)
#             loss = loss_fn(model(x_batch), y_batch)
#             loss.backward()
#             optim.step()
#     if device.type == "cuda":
#         torch.cuda.synchronize()
#     train_sec = time.perf_counter() - t0

#     metrics = evaluate(model, val_loader, loss_fn)
#     return {**cfg, "model": model_type, "train_sec": round(train_sec, 2), **metrics}


# def main():
#     X = np.load("data/X_train.npy")
#     y = np.load("data/y_train.npy")

#     X_tr, X_val, y_tr, y_val = train_test_split(
#         X, y, test_size=0.15, random_state=9575, stratify=y
#     )

#     X_tr_gpu = torch.from_numpy(X_tr).float().to(device)
#     y_tr_gpu = torch.from_numpy(y_tr).long().to(device)
#     X_val_gpu = torch.from_numpy(X_val).float().to(device)
#     y_val_gpu = torch.from_numpy(y_val).long().to(device)

#     train_ds = TensorDataset(torch.from_numpy(X_tr_gpu).float(), torch.from_numpy(y_tr_gpu).long())
#     val_ds = TensorDataset(torch.from_numpy(X_val_gpu).float(), torch.from_numpy(y_val_gpu).long())

#     results = []

#     # tune logreg
#     logreg_grid = {
#         "lr": [1e-3, 1e-2, 5e-2],
#         "weight_decay": [0.0, 1e-4, 1e-3],
#         "batch_size": [256, 512, 1024],
#         "epochs": [15],
#     }
#     for vals in itertools.product(*logreg_grid.values()):
#         cfg = dict(zip(logreg_grid.keys(), vals))
#         res = run_trial("logreg", cfg, train_ds, val_ds)
#         results.append(res)
#         print(f"[logreg] {cfg} -> acc={res['val_acc']:.4f}, f1={res['val_macro_f1']:.4f}, t={res['train_sec']}s")

#     # tune neural net
#     mlp_grid = {
#         "hidden_dims": [(128, 64), (256, 128), (256, 64)],
#         "lr": [1e-3, 3e-3, 1e-2],
#         "weight_decay": [0.0, 1e-4],
#         "batch_size": [256, 512, 1024],
#         "epochs": [20],
#     }
#     for vals in itertools.product(*mlp_grid.values()):
#         cfg = dict(zip(mlp_grid.keys(), vals))
#         res = run_trial("mlp", cfg, train_ds, val_ds)
#         results.append(res)
#         print(f"[mlp] {cfg} -> acc={res['val_acc']:.4f}, f1={res['val_macro_f1']:.4f}, t={res['train_sec']}s")

#     df = pd.DataFrame(results)
#     df.to_csv("tuning_results.csv", index=False)

#     for m in ["logreg", "mlp"]:
#         best = df[df["model"] == m].sort_values("val_macro_f1", ascending=False).iloc[0]
#         print(f"\nBest {m}:\n{best.to_dict()}")

# if __name__ == "__main__":
#     main()

import itertools
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from models import LogisticRegression, MLP

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 12390):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, X_val_gpu, y_val_gpu, loss_fn):
    model.eval()
    logits = model(X_val_gpu)
    val_loss = loss_fn(logits, y_val_gpu).item()
    y_pred = logits.argmax(dim=1).cpu().numpy()
    y_true = y_val_gpu.cpu().numpy()
    return {
        "val_loss": val_loss,
        "val_acc": accuracy_score(y_true, y_pred),
        "val_macro_f1": f1_score(y_true, y_pred, average="macro"),
    }


def run_trial(model_type, cfg, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_gpu):
    set_seed(12390)

    if model_type == "logreg":
        model = LogisticRegression()
    elif model_type == "mlp":
        model = MLP(hidden_dims=cfg["hidden_dims"])
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model = model.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optim = torch.optim.Adam(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )

    n = len(y_tr_gpu)
    bs = cfg["batch_size"]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            x_batch = X_tr_gpu[idx]
            y_batch = y_tr_gpu[idx]

            optim.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optim.step()

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0

    metrics = evaluate(model, X_val_gpu, y_val_gpu, loss_fn)
    return {**cfg, "model": model_type, "train_sec": round(train_sec, 2), **metrics}


def main():
    print(f"Using device: {device}")

    X = np.load("data/X_train.npy")
    y = np.load("data/y_train.npy")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.15, random_state=9575, stratify=y
    )

    # Move dataset to VRAM once
    X_tr_gpu = torch.from_numpy(X_tr).float().to(device)
    y_tr_gpu = torch.from_numpy(y_tr).long().to(device)
    X_val_gpu = torch.from_numpy(X_val).float().to(device)
    y_val_gpu = torch.from_numpy(y_val).long().to(device)

    results = []

    # tune logreg
    logreg_grid = {
        "lr": [1e-3, 1e-2, 5e-2],
        "weight_decay": [0.0, 1e-4, 1e-3],
        "batch_size": [256, 512, 1024],
        "epochs": [15],
    }
    for vals in itertools.product(*logreg_grid.values()):
        cfg = dict(zip(logreg_grid.keys(), vals))
        res = run_trial("logreg", cfg, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_gpu)
        results.append(res)
        print(f"[logreg] {cfg} -> acc={res['val_acc']:.4f}, f1={res['val_macro_f1']:.4f}, t={res['train_sec']}s")

    # tune neural net
    mlp_grid = {
        "hidden_dims": [(128, 64), (256, 128), (256, 64)],
        "lr": [1e-3, 3e-3, 1e-2],
        "weight_decay": [0.0, 1e-4],
        "batch_size": [256, 512, 1024],
        "epochs": [20],
    }
    for vals in itertools.product(*mlp_grid.values()):
        cfg = dict(zip(mlp_grid.keys(), vals))
        res = run_trial("mlp", cfg, X_tr_gpu, y_tr_gpu, X_val_gpu, y_val_gpu)
        results.append(res)
        print(f"[mlp] {cfg} -> acc={res['val_acc']:.4f}, f1={res['val_macro_f1']:.4f}, t={res['train_sec']}s")

    df = pd.DataFrame(results)
    df.to_csv("tuning_results.csv", index=False)

    for m in ["logreg", "mlp"]:
        best = df[df["model"] == m].sort_values("val_macro_f1", ascending=False).iloc[0]
        print(f"\nBest {m}:\n{best.to_dict()}")


if __name__ == "__main__":
    main()

    # results:
    # Best logreg:
    # {'lr': 0.05, 'weight_decay': 0.0, 'batch_size': 256, 'epochs': 15, 'model': 'logreg', 'train_sec': 23.38, 'val_loss': 0.6475892663002014, 'val_acc': 0.7138062591434554, 'val_macro_f1': 0.5585491714477416, 'hidden_dims': nan}

    # Best mlp:
    # {'lr': 0.003, 'weight_decay': 0.0, 'batch_size': 256, 'epochs': 20, 'model': 'mlp', 'train_sec': 51.23, 'val_loss': 0.21170730888843536, 'val_acc': 0.9153495309945211, 'val_macro_f1': 0.8758950447152843, 'hidden_dims': (256, 128)}