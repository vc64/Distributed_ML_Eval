import argparse
import os
import resource
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from load_data_util import build_dataloader
from models import LogisticRegression, MLP

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import csv
from pathlib import Path

from contextlib import nullcontext

def setup_distributed():
    # sets num threads per cpu to 1, or whatever OMP_NUM_THREADS is set to
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))

    if world_size > 1:
        dist.init_process_group(backend="gloo", init_method="env://")
    return rank, world_size

@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    for batch_x, batch_y in loader:
        logits = model(batch_x)
        preds.append(logits.argmax(dim=1).numpy())
        targets.append(batch_y.numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return acc, macro_f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "mlp"], required=True)
    parser.add_argument("--global-batch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--use-mmap", action="store_true")
    parser.add_argument("--trial", type=int, default=1)
    parser.add_argument("--mem-limit", type=str, default="1g")
    parser.add_argument("--results-file", type=str, default="results/scaling_results.csv")
    parser.add_argument("--no-sync", action="store_true", help="Disable DDP AllReduce for timing breakdown")
    args = parser.parse_args()

    # create process group and set up distributed
    rank, world_size = setup_distributed()
    is_distributed = world_size > 1

    # keep global batch size fixed across varying number of nodes
    local_batch_size = args.global_batch_size // world_size

    # make dataloader
    train_loader, train_sampler = build_dataloader(
        x_path="data/X_train.npy",
        y_path="data/y_train.npy",
        batch_size=local_batch_size,
        distributed=is_distributed,
        use_mmap=args.use_mmap,
        shuffle=True,
    )

    # build model3. Build model and wrap in DDP only when world_size > 1
    torch.manual_seed(12390)
    if args.model == "logreg":
        model = LogisticRegression()
    elif args.model == "mlp":
        model = MLP(hidden_dims=(256, 128))
    else:
        raise ValueError(f"Unknown model_type: {args.model}")

    # wrap with DDP for distributed model
    if is_distributed:
        model = DDP(model)

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # synchronize timing across all containers
    if is_distributed:
        dist.barrier()
    t0 = time.perf_counter()

    # training
    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            sync_ctx = model.no_sync() if (is_distributed and args.no_sync) else nullcontext()
            with sync_ctx:
                loss = loss_fn(model(batch_x), batch_y)
                loss.backward()
            optimizer.step()

    # synchronize again to get final time taken
    if is_distributed:
        dist.barrier()
    train_sec = time.perf_counter() - t0

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(f"[Rank {rank}/{world_size}] time={train_sec:.2f}s | peak_rss={peak_mb:.1f} MB")

    # capture the highest peak RSS across all workers
    max_rss_mb = peak_mb
    if is_distributed:
        rss_tensor = torch.tensor([peak_mb], dtype=torch.float32)
        dist.all_reduce(rss_tensor, op=dist.ReduceOp.MAX)
        max_rss_mb = rss_tensor.item()

    if rank == 0:
        test_loader, _ = build_dataloader(
            x_path="data/X_test.npy",
            y_path="data/y_test.npy",
            batch_size=2048,
            distributed=False,
            use_mmap=args.use_mmap,
            shuffle=False,
        )
        eval_model = model.module if is_distributed else model
        test_acc, test_f1 = evaluate(eval_model, test_loader)
        print(f"[Rank 0] test_acc={test_acc:.4f} | test_macro_f1={test_f1:.4f}")

        out_path = Path(args.results_file)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not out_path.exists()

        with out_path.open("a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "model", "world_size", "trial", "global_batch_size",
                    "local_batch_size", "epochs", "lr", "mem_limit",
                    "train_sec", "max_peak_rss_mb", "test_acc", "test_macro_f1",
                ])
            writer.writerow([
                args.model, world_size, args.trial, args.global_batch_size,
                local_batch_size, args.epochs, args.lr, args.mem_limit,
                round(train_sec, 4), round(max_rss_mb, 2),
                round(test_acc, 4), round(test_f1, 4),
            ])

    if is_distributed:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
