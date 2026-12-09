# Random Forest

## what

Trains the same Covertype rf model with Spark, while changing the number of worker containers (each with 1 CPU code and 1 GiB mem) from 1 through 16. Each node is its own container.

Uses 50 trees, max depth 20, random seed 42.
Records data prep time, fitting time, and accuracy + macro F1.

## files

- `rf_load_data.py` downloads Covertype, makes a reproducible stratified
  80/20 train/test split, and writes parquet files under `data/`
- `spark_baseline.py` reads those files, assembles feature vectors, partitions
  training data to match worker cores, trains Spark MLlib's random forest,
  evaluates the test set, and records the run
- `spark_tree_parallel.py` trains the forest tree-parallel on Spark: each
  task reads the full training set and fits its share of the trees with
  scikit-learn, and the driver collects them (see below)
- `docker-compose.yml` starts the Spark master, scalable worker containers,
  and a client container that runs the Spark driver
- `Dockerfile.spark` and `requirements-spark.txt` define the shared Spark
  runtime image used by those containers
- `run_baseline.py` and `sk_model.py` train the single-node scikit-learn
  baseline (one core, `n_jobs=1`, same trees/depth/seed) in the `sklearn`
  container
- `container_metrics.py` runs on the host during each fit: it samples every
  worker container's memory and CPU from its cgroup, then joins them with the
  rows and branches each training script reports (see "Per-worker metrics")
- `plot_results.py` turns the results CSVs into figures and a Markdown table
  under `results/plots/` (needs matplotlib and pandas in `.venv`)
- `plot_performance.py` takes the performance metrics (accuracy and macro F1)
  for random forest and plots them in a comparable fashion to the logistic
  regression and mlp performance plot.

## Spark roles

The client container runs the driver, which builds the job and asks the master for resources. The master assigns work to Spark workers (the simulated nodes); workers launch executors that run the training tasks. The parquet data is mounted into the client and worker containers. The driver collects test predictions to calculate metrics.

The split is created once and reused for all runs. Training data is
repartitioned to `worker count × cores per worker` because the parquet input
originally exposed only two Spark partitions. Repartitioning gives Spark
enough tasks to schedule across the configured cores. Its time is included in
`data_prep_seconds`; `training_seconds` measures the forest's `.fit()` call.
Add those two fields to estimate preparation-plus-fit time; Spark startup and
test evaluation are outside those timers.

Before the data is loaded, the driver waits for every executor to register,
and `spark.shuffle.reduceLocality.enabled` is off. Without both, the
repartitioned partitions were all placed (and cached) on the one executor
that read the parquet file, and Spark's locality kept every fit task there:
MLlib runs before 2026-12-07T22:45Z trained on a single worker whatever the
worker count, which is why they did not speed up.

From the repository root, prepare the fixed, stratified Covertype split:

```bash
.venv/bin/python random_forest/rf_load_data.py
```

The Spark local baseline runs with:

```bash
.venv/bin/python random_forest/spark_baseline.py \
  --master 'local[4]' --node-cores 4
```

## Running the full experiment

From the repository root:

```bash
bash random_forest/run_experiment.sh            # 2 rounds
ROUNDS=3 bash random_forest/run_experiment.sh
```

It downloads and splits the data if `data/` has none, then runs the
scikit-learn baseline and Spark with every worker count in `WORKER_COUNTS`
(default 1 to 16; e.g. `WORKER_COUNTS="1 2 4 8"` for the shorter run). Even rounds run
in reverse order, so drift over time shows up as a difference between rounds.
CPU model, core speeds, power state and the core pinning are appended to
`results/host_info.txt`. Per-worker metrics go to `results/worker_metrics.csv`
(see below).

To plot the results afterwards:

```bash
uv venv .venv && uv pip install --python .venv/bin/python matplotlib pandas
.venv/bin/python random_forest/plot_results.py   # --since <UTC time> to pick runs
```

Before running on a new computer:

- Check the cores with `lscpu -e=CPU,MAXMHZ`. The default pinning needs at
  least 12 logical CPUs, and assumes cores 4-11 are all the same type. If not,
  copy `random_forest/.env.example` to `random_forest/.env` and pick cores of
  the same speed for every worker and for scikit-learn.
- Keep the laptop plugged in and the power profile unchanged during the run,
  and close heavy background apps.
- Only compare timings from the same computer.
- Check nothing else is using the GPU (`nvidia-smi`) on hosts where the GPU
  shares memory with the CPU, such as the NVIDIA GB10: GPU inference there
  slowed single-core tree fitting about 1.75x.

## Per-worker metrics

During every fit, `container_metrics.py sample` (pinned to the shell variable `SAMPLER_CPUSET`,
default core 3) reads each container's cgroup every 0.25 s. The training
scripts take `--run-id` and `--metrics-file` and write the fit's start/end
time and per-worker workload as JSON. `container_metrics.py summarize` joins
the two and appends one row per container to `results/worker_metrics.csv`;
the raw samples and JSON stay in `results/runs/`. Every results CSV carries the
same `run_id`.

| column | meaning |
| --- | --- |
| `avg_cpu_cores` | CPU time used during the fit / fit wall time (1.0 = one core busy) |
| `peak_memory_mb` | highest sampled cgroup memory, including page cache |
| `peak_anon_mb` | highest sampled process (anonymous) memory |
| `peak_swap_mb` | highest sampled swap use; it can be left over from earlier runs |
| `memory_limit_hits` | times the container reached its memory limit during the fit |
| `rows_held` | training rows the worker holds: its cached partitions (MLlib) or the whole set (tree-parallel, sklearn) |
| `rows_read` | MLlib: records the worker read across every stage of the fit; tree-parallel and sklearn: bootstrap rows drawn (trees x rows) |
| `trees`, `branches` | trees fitted and their split nodes; MLlib has none per worker, because the driver chooses every split from all workers' statistics |
| `model_branches_total` | split nodes in the whole forest |

Memory is sampled, so spikes shorter than 0.25 s can be missed. The
`spark-client` row is the driver.

## Docker Spark Cluster

Install Docker Engine/Desktop and the Docker Compose plugin. Each container
is pinned to its own physical core with `cpuset`. Defaults (override in
`random_forest/.env`):

| container | cores | memory |
| --- | --- | --- |
| `spark-master` | 0 | 768m |
| `spark-client` (driver) | 1-2 | 2g |
| `spark-worker-1` … `spark-worker-8` | 4 … 11 | 1280m each |
| `spark-worker-9` … `spark-worker-16` | 12 … 19 (needs a 20-core host; set in `.env`) | 1280m each |
| `sklearn` | 4 (shared with `spark-worker-1`; never run both at once) | 1280m |

Workers are separate services, so start only the ones a run needs. Build and
start one master, one worker, and the client container:

```bash
docker compose -f random_forest/docker-compose.yml up -d --build \
  spark-master spark-client spark-worker-1
```

Wait for the worker to register; the Spark master UI is at
`http://localhost:8080`. Run the baseline from the client container:

```bash
docker compose -f random_forest/docker-compose.yml exec spark-client \
  python /app/spark_baseline.py \
  --data-dir /data \
  --master spark://spark-master:7077 \
  --driver-host spark-client \
  --trees 50 \
  --max-depth 20 \
  --random-state 42 \
  --node-count 1 \
  --node-cores 1 \
  --node-memory 1280m \
  --executor-cores 1 \
  --executor-memory 768m
```

For each scaling point, start that many workers and pass the matching
`--node-count`. For example, for two workers:

```bash
docker compose -f random_forest/docker-compose.yml up -d \
  spark-master spark-client spark-worker-1 spark-worker-2
docker compose -f random_forest/docker-compose.yml exec spark-client \
  python /app/spark_baseline.py --data-dir /data \
  --master spark://spark-master:7077 --driver-host spark-client \
  --trees 50 --max-depth 20 --random-state 42 \
  --node-count 2 --node-cores 1 --node-memory 1280m \
  --executor-cores 1 --executor-memory 768m
```

Repeat with worker/node counts `1`, `2`, `4`, and `8`. Before scaling down,
stop the extra workers (`docker compose ... stop spark-worker-3 ...`) so the
master does not hand them tasks. By default,
manual runs append to `results/spark_random_forest_runs.csv` on the host.
Shut down the cluster when finished:

```bash
docker compose -f random_forest/docker-compose.yml down
```

## Tree-parallel Spark forest

Spark MLlib splits the training *rows* across workers and grows all trees one
level at a time. Every level is a Spark job that ends in a shuffle and a
driver round trip, so most of its time is fixed overhead that more workers do
not reduce. `spark_tree_parallel.py` splits the *trees* instead: Spark only
hands each worker a list of tree seeds. Each worker reads the whole training
set from its `/data` mount and fits its trees with scikit-learn, without
talking to other workers. The driver collects the trees (about 2.6 MB each)
and averages their class probabilities.

Bootstrap samples and seeds are drawn exactly as scikit-learn's
`RandomForestClassifier` draws them, so the forest is identical to the
single-core baseline (same predictions). The trade-off is that every worker
must hold the full training set: about 350 MB of Python memory per worker
here, which is why it uses a 512m executor heap. Row-parallel MLlib is still
needed when the data does not fit on one machine.

```bash
docker compose -f random_forest/docker-compose.yml exec spark-client \
  python /app/spark_tree_parallel.py --data-dir /data \
  --master spark://spark-master:7077 --driver-host spark-client \
  --trees 50 --max-depth 20 --random-state 42 \
  --node-count 2 --node-cores 1 --node-memory 1280m \
  --executor-cores 1 --executor-memory 512m
```

Runs append to `results/spark_tree_parallel_runs.csv`. `training_seconds` is
the wall time of the Spark job, including each task's data load
(`task_load_seconds_max`) and Python worker startup; `task_fit_seconds_max`
is the slowest task's fitting time. PySpark does not split the 50 seeds
evenly: it batches them in groups of `50 // workers`, so with 4 workers the
tasks get 12, 12, 12 and 14 trees, and with 8 workers seven get 6 and one
gets 8. The slowest task sets the time. More than 50 workers cannot help.

## scikit-learn baseline

The `sklearn` container uses the same image, one pinned core and the memory
of one Spark worker. It trains with `n_jobs=1`, 50 trees, max depth 20 and
seed 42:

```bash
docker compose -f random_forest/docker-compose.yml up -d sklearn
docker compose -f random_forest/docker-compose.yml exec sklearn \
  python /app/run_baseline.py --data-dir /data \
  --trees 50 --max-depth 20 --random-state 42
```

Runs append to `results/random_forest_runs.csv`. Differences that remain
between the two models:

- Spark tests at most `maxBins=32` split thresholds per feature;
  scikit-learn tests every threshold.
- Spark draws bootstrap samples with Poisson weights; scikit-learn samples
  rows with replacement.
- Spark's `training_seconds` includes job scheduling on a running cluster,
  and its driver has 2 cores of its own. scikit-learn's time covers only
  `.fit()` on one core.

These are simulated nodes on one physical host, so the containers share its
hardware. The existing `distributed_test` ping demo is separate from this
Spark cluster.

## AI use

GitHub Copilot and Claude by Anthropic assisted with code generation in this folder, 
mainly with `run_baseline.py` and assistance with Spark and Docker. I am responsible 
for reviewing and understanding the code and validating the rf results.
