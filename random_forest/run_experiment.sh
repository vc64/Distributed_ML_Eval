#!/usr/bin/env bash
# Runs the scikit-learn baseline and both Spark random forests (MLlib and
# tree-parallel) with each worker count in WORKER_COUNTS (default 1-16),
# ROUNDS times (default 2). Even
# rounds run the configurations in reverse order, so drift over time (heat,
# battery, background load) shows up as a difference between rounds instead
# of favoring one configuration.
#
# Usage, from the repository root:
#   bash random_forest/run_experiment.sh            # 2 rounds
#   ROUNDS=3 bash random_forest/run_experiment.sh
#   WORKER_COUNTS="1 2 4 8" bash random_forest/run_experiment.sh
#
# Counts above 8 need WORKER9_CPUSET... set in random_forest/.env for this
# host (see .env.example); the compose file defines up to 16 workers.
#
# Results append to results/random_forest_runs.csv (scikit-learn),
# results/spark_random_forest_runs.csv (Spark MLlib) and
# results/spark_tree_parallel_runs.csv (Spark tree-parallel). Host details go
# to results/host_info.txt.
#
# During each fit a host-side sampler (container_metrics.py, pinned to
# SAMPLER_CPUSET, default core 3) polls every worker container's cgroup, and
# the training scripts report per-worker rows and branches. One row per
# worker per run is appended to results/worker_metrics.csv; the raw samples
# and per-run JSON stay in results/runs/, keyed by the run_id column that
# every results CSV now carries.
set -euo pipefail

cd "$(dirname "$0")/.."
ROUNDS=${ROUNDS:-2}
WORKER_COUNTS=${WORKER_COUNTS:-$(seq -s ' ' 1 16)}
MAX_WORKERS=$(printf '%s\n' $WORKER_COUNTS | sort -n | tail -1)
DC="docker compose -f random_forest/docker-compose.yml"
OWNER="$(id -u):$(id -g)"

# Create these as the current user; otherwise Docker creates the bind-mount
# folders as root and the data loader cannot write into them.
mkdir -p data results results/runs

{
  echo "== $(date -Is)"
  lscpu | grep -E "Model name|^CPU\(s\)"
  lscpu -e=CPU,CORE,MAXMHZ 2>/dev/null || true
  cat /sys/class/power_supply/*/online 2>/dev/null | sed 's/^/power_online: /' || true
  powerprofilesctl get 2>/dev/null | sed 's/^/power_profile: /' || true
  free -g
  $DC config | grep cpuset
} >> results/host_info.txt

$DC build -q

if [ ! -f data/train_data.parquet ]; then
  echo "== preparing data"
  $DC run --rm --no-deps -e SCIKIT_LEARN_DATA=/tmp/skd \
    -v "$PWD:/work" -w /work sklearn \
    sh -c "python random_forest/rf_load_data.py && chown -R $OWNER data"
fi

SAMPLER_PID=""
start_sampler() {
  local run_id=$1 service targets=()
  shift
  for service in "$@"; do
    targets+=("$service=$($DC ps -q "$service")")
  done
  taskset -c "${SAMPLER_CPUSET:-3}" python3 random_forest/container_metrics.py sample \
    --out "results/runs/$run_id.samples.csv" "${targets[@]}" &
  SAMPLER_PID=$!
}

stop_sampler() {
  kill "$SAMPLER_PID" 2>/dev/null || true
  wait "$SAMPLER_PID" 2>/dev/null || true
}

summarize() {
  python3 random_forest/container_metrics.py summarize \
    --samples "results/runs/$1.samples.csv" --metrics "results/runs/$1.json" \
    --round "$2" || echo "worker metrics failed for run $1" >&2
}

new_run_id() {
  echo "$(date +%Y%m%dT%H%M%S)-$1"
}

wait_for_workers() {
  local want=$1 alive=""
  for _ in $(seq 90); do
    alive=$(curl -s localhost:8080/json/ 2>/dev/null \
      | python3 -c "import json,sys; print(json.load(sys.stdin)['aliveworkers'])" 2>/dev/null || true)
    [ "$alive" = "$want" ] && return 0
    sleep 2
  done
  echo "expected $want alive Spark workers, master reports '${alive}'" >&2
  return 1
}

run_sklearn() {
  echo "== round $1: sklearn"
  $DC stop $(for i in $(seq 1 "$MAX_WORKERS"); do echo spark-worker-$i; done) spark-client >/dev/null 2>&1 || true
  $DC up -d sklearn >/dev/null 2>&1
  local run_id
  run_id=$(new_run_id sklearn)
  start_sampler "$run_id" sklearn
  $DC exec -T sklearn python /app/run_baseline.py --data-dir /data \
    --trees 50 --max-depth 20 --random-state 42 \
    --run-id "$run_id" --metrics-file "/app/results/runs/$run_id.json" \
    | grep -E "training_seconds|accuracy|macro_f1"
  stop_sampler
  summarize "$run_id" "$1"
  $DC stop sklearn >/dev/null 2>&1
}

run_spark() {
  local round=$1 n=$2 run_id services
  echo "== round $round: spark, $n workers"
  if [ "$n" -lt "$MAX_WORKERS" ]; then
    $DC stop $(for i in $(seq $((n + 1)) "$MAX_WORKERS"); do echo spark-worker-$i; done) >/dev/null 2>&1 || true
  fi
  $DC up -d spark-master spark-client \
    $(for i in $(seq 1 "$n"); do echo spark-worker-$i; done) >/dev/null 2>&1
  wait_for_workers "$n"
  services="spark-client $(for i in $(seq 1 "$n"); do echo spark-worker-$i; done)"

  run_id=$(new_run_id "mllib-$n")
  # shellcheck disable=SC2086
  start_sampler "$run_id" $services
  $DC exec -T spark-client python /app/spark_baseline.py --data-dir /data \
    --master spark://spark-master:7077 --driver-host spark-client \
    --trees 50 --max-depth 20 --random-state 42 \
    --node-count "$n" --node-cores 1 --node-memory 1280m \
    --executor-cores 1 --executor-memory 768m \
    --run-id "$run_id" --metrics-file "/app/results/runs/$run_id.json" 2>&1 \
    | grep -E "^(data_prep_seconds|training_seconds|accuracy|macro_f1)|Exception" || true
  stop_sampler
  summarize "$run_id" "$round"

  echo "== round $round: spark tree-parallel, $n workers"
  # Smaller executor heap: the JVM does little here, and each worker's
  # Python process needs ~350 MB of the container's memory outside it.
  run_id=$(new_run_id "treepar-$n")
  # shellcheck disable=SC2086
  start_sampler "$run_id" $services
  $DC exec -T spark-client python /app/spark_tree_parallel.py --data-dir /data \
    --master spark://spark-master:7077 --driver-host spark-client \
    --trees 50 --max-depth 20 --random-state 42 \
    --node-count "$n" --node-cores 1 --node-memory 1280m \
    --executor-cores 1 --executor-memory 512m \
    --run-id "$run_id" --metrics-file "/app/results/runs/$run_id.json" 2>&1 \
    | grep -E "^(hosts_used|task_load_seconds_max|task_fit_seconds_max|training_seconds|accuracy|macro_f1)|Exception" || true
  stop_sampler
  summarize "$run_id" "$round"
}

for round in $(seq 1 "$ROUNDS"); do
  if [ $((round % 2)) -eq 1 ]; then
    order="sklearn $WORKER_COUNTS"
  else
    order="$(printf '%s\n' $WORKER_COUNTS | tac | tr '\n' ' ')sklearn"
  fi
  for config in $order; do
    if [ "$config" = sklearn ]; then
      run_sklearn "$round"
    else
      run_spark "$round" "$config"
    fi
  done
done

# Containers write results as root; hand the files back to the current user.
$DC run --rm --no-deps -v "$PWD/results:/r" sklearn chown -R "$OWNER" /r
$DC down >/dev/null 2>&1
echo "== done"
