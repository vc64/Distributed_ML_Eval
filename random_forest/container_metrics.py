"""Per-worker resource metrics for random forest runs, collected on the host.

`sample` polls the cgroup v2 files of the given containers until it is
stopped (SIGTERM/SIGINT) and writes one CSV row per container per poll.
`summarize` joins those samples with the metrics file a training script
wrote (fit window and per-worker workload) and appends one row per worker to
results/worker_metrics.csv.

Memory is sampled, so spikes shorter than the poll interval can be missed;
the kernel's exact `memory.peak` cannot be reset without root, and the
containers live across several runs.
"""

import argparse
import csv
import json
import signal
import subprocess
import sys
import time
from pathlib import Path

SAMPLE_FIELDS = [
    "epoch",
    "label",
    "memory_bytes",
    "anon_bytes",
    "swap_bytes",
    "memory_max_events",
    "cpu_usage_usec",
]

SUMMARY_FIELDS = [
    "run_id",
    "round",
    "model",
    "node_count",
    "worker",
    "role",
    "fit_seconds",
    "avg_cpu_cores",
    "peak_memory_mb",
    "peak_anon_mb",
    "peak_swap_mb",
    "memory_limit_hits",
    "tasks",
    "trees",
    "rows_held",
    "rows_read",
    "branches",
    "model_branches_total",
    "samples",
]


def cgroup_dir(container_id):
    full_id = subprocess.run(
        ["docker", "inspect", "-f", "{{.Id}}", container_id],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return Path(f"/sys/fs/cgroup/system.slice/docker-{full_id}.scope")


def read_keyed(path, *keys):
    values = dict(line.split() for line in path.read_text().splitlines())
    return [int(values[key]) for key in keys]


def sample(args):
    targets = []
    for pair in args.containers:
        label, container_id = pair.split("=", 1)
        try:
            targets.append((label, cgroup_dir(container_id)))
        except subprocess.CalledProcessError:
            print(f"container_metrics: no running container for {label}", file=sys.stderr)

    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    with open(args.out, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(SAMPLE_FIELDS)
        while not stopping:
            now = time.time()
            for label, directory in targets:
                try:
                    memory = int((directory / "memory.current").read_text())
                    swap = int((directory / "memory.swap.current").read_text())
                    (anon,) = read_keyed(directory / "memory.stat", "anon")
                    (max_events,) = read_keyed(directory / "memory.events", "max")
                    (usage,) = read_keyed(directory / "cpu.stat", "usage_usec")
                except (FileNotFoundError, ValueError):
                    continue  # container stopped mid-run
                writer.writerow([f"{now:.3f}", label, memory, anon, swap, max_events, usage])
            out.flush()
            time.sleep(args.interval)


def summarize(args):
    run = json.loads(Path(args.metrics).read_text())
    fit_start, fit_end = run["fit_start"], run["fit_end"]

    samples = {}
    with open(args.samples, newline="") as handle:
        for row in csv.DictReader(handle):
            samples.setdefault(row["label"], []).append(
                {key: float(value) for key, value in row.items() if key != "label"}
            )

    rows = []
    for label, series in samples.items():
        series.sort(key=lambda s: s["epoch"])
        window = [s for s in series if fit_start <= s["epoch"] <= fit_end]
        # CPU: usage counter delta across the fit window, using the samples
        # just outside it so the whole window is covered.
        before = [s for s in series if s["epoch"] <= fit_start] or series[:1]
        after = [s for s in series if s["epoch"] >= fit_end] or series[-1:]
        first, last = before[-1], after[0]
        elapsed = last["epoch"] - first["epoch"]
        avg_cpu = (last["cpu_usage_usec"] - first["cpu_usage_usec"]) / 1e6 / elapsed if elapsed > 0 else None
        window = window or [first, last]

        workload = run["workers"].get(label, {})
        rows.append(
            {
                "run_id": run["run_id"],
                "round": args.round,
                "model": run["model"],
                "node_count": run["node_count"],
                "worker": label,
                "role": "driver" if label == "spark-client" else "worker",
                "fit_seconds": f"{fit_end - fit_start:.3f}",
                "avg_cpu_cores": f"{avg_cpu:.3f}" if avg_cpu is not None else "",
                "peak_memory_mb": f"{max(s['memory_bytes'] for s in window) / 2**20:.1f}",
                "peak_anon_mb": f"{max(s['anon_bytes'] for s in window) / 2**20:.1f}",
                "peak_swap_mb": f"{max(s['swap_bytes'] for s in window) / 2**20:.1f}",
                "memory_limit_hits": int(last["memory_max_events"] - first["memory_max_events"]),
                "tasks": workload.get("tasks", ""),
                "trees": workload.get("trees", ""),
                "rows_held": workload.get("rows_held", ""),
                "rows_read": workload.get("rows_read", ""),
                "branches": workload.get("branches", ""),
                "model_branches_total": run.get("branches_total", ""),
                "samples": len(window),
            }
        )

    rows.sort(key=lambda r: (r["role"], r["worker"]))
    out = Path(args.out)
    write_header = not out.exists() or out.stat().st_size == 0
    with open(out, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(
            f"  {r['worker']:<15} cpu={r['avg_cpu_cores']:>5} "
            f"peak_mem={r['peak_memory_mb']:>7}MB anon={r['peak_anon_mb']:>7}MB "
            f"swap={r['peak_swap_mb']}MB limit_hits={r['memory_limit_hits']} "
            f"rows_held={r['rows_held']} rows_read={r['rows_read']} branches={r['branches']}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sampler = commands.add_parser("sample")
    sampler.add_argument("--out", required=True)
    sampler.add_argument("--interval", type=float, default=0.25)
    sampler.add_argument("containers", nargs="+", help="label=container_id pairs")

    summary = commands.add_parser("summarize")
    summary.add_argument("--samples", required=True)
    summary.add_argument("--metrics", required=True)
    summary.add_argument("--round", default="")
    summary.add_argument("--out", default="results/worker_metrics.csv")

    args = parser.parse_args()
    if args.command == "sample":
        sample(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
