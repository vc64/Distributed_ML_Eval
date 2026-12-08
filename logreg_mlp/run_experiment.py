import subprocess
from pathlib import Path
import argparse

IMAGE_NAME = "distributed_ml_eval:latest"
COMPOSE_FILE = Path("docker-compose.exp.yml")

# Experiment configuration
MODELS = [
    {"model": "logreg", "lr": 0.05, "epochs": 15, "global_batch_size": 2048},
    {"model": "mlp", "lr": 0.003, "epochs": 20, "global_batch_size": 2048},
]
WORKER_COUNTS = [1, 2, 3, 4, 6, 8, 12, 16]
MEM_LIMIT = "1g"
CPUS_PER_WORKER = "1.0"
RESULTS_FILE = "results/scaling_results.csv"


def write_compose_file(world_size, cfg, trial, no_sync=False):
    # write the docker compose per experiment
    cmd_args = [
        f'"--model"', f'"{cfg["model"]}"',
        f'"--global-batch-size"', f'"{cfg["global_batch_size"]}"',
        f'"--epochs"', f'"{cfg["epochs"]}"',
        f'"--lr"', f'"{cfg["lr"]}"',
        f'"--trial"', f'"{trial}"',
        f'"--mem-limit"', f'"{MEM_LIMIT}"',
        f'"--results-file"', f'"{RESULTS_FILE}"',
    ]

    if no_sync:
        cmd_args.append('"--no-sync"')

    cmd_str = ", ".join(cmd_args)

    lines = [
        "x-worker-common: &worker-common",
        f"  image: {IMAGE_NAME}",
        "  volumes:",
        "    - ../data:/app/data:ro",
        "    - ./results:/app/results",
        "  networks:",
        "    - ml_net",
        f'  cpus: "{CPUS_PER_WORKER}"',
        f"  mem_limit: {MEM_LIMIT}",
        f"  memswap_limit: {MEM_LIMIT}",
        "  environment: &common-env",
        "    MASTER_ADDR: worker0",
        '    MASTER_PORT: "29500"',
        f'    WORLD_SIZE: "{world_size}"',
        '    OMP_NUM_THREADS: "1"',
        '    MKL_NUM_THREADS: "1"',
        "    GLOO_SOCKET_IFNAME: eth0",
        f"  command: [{cmd_str}]",
        "",
        "services:",
    ]

    for rank in range(world_size):
        lines.extend([
            f"  worker{rank}:",
            "    <<: *worker-common",
            "    environment:",
            "      <<: *common-env",
            f'      RANK: "{rank}"',
        ])

    lines.extend([
        "",
        "networks:",
        "  ml_net:",
        "    driver: bridge",
        "",
    ])
    COMPOSE_FILE.write_text("\n".join(lines))


def run_cmd(cmd, check=True):
    return subprocess.run(cmd, check=check)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-sync", action="store_true", help="Disable DDP AllReduce for timing breakdown")
    parser.add_argument("--trials", type=int, default=3, help="Number of trials per configuration")
    args = parser.parse_args()

    RESULTS_FILE = RESULTS_FILE.split(".csv")[0] + "_no_sync.csv" if args.no_sync else RESULTS_FILE

    Path("results").mkdir(exist_ok=True)

    # build docker image once before running experiment
    print(f"Building image {IMAGE_NAME}...")
    run_cmd(["docker", "build", "-t", IMAGE_NAME, "."])

    # run every (model, world_size, trial) combination
    for cfg in MODELS:
        for world_size in WORKER_COUNTS:
            for trial in range(1, args.trials + 1):
                mode = "no_sync" if args.no_sync else "ddp"
                print(f"\n=== mode={mode} | model={cfg['model']} | workers={world_size} | trial={trial}/{args.trials} ===")
                write_compose_file(world_size, cfg, trial, args.no_sync)

                try:
                    # --abort-on-container-exit stops all workers if one crashes/OOMs
                    res = run_cmd(
                        ["docker", "compose", "-f", str(COMPOSE_FILE), "up", "--abort-on-container-exit"],
                        check=False,
                    )
                    if res.returncode != 0:
                        print(f"[WARN] Non-zero exit code ({res.returncode}) for {cfg['model']} K={world_size} trial={trial}")
                finally:
                    # always clean up containers and network before the next run
                    run_cmd(
                        ["docker", "compose", "-f", str(COMPOSE_FILE), "down", "--remove-orphans"],
                        check=False,
                    )

    print(f"\nDone! Results saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
