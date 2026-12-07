# Random Forest

## what

Trains the same Covertype rf model with Spark, while changing the number of worker containers (each with 1 CPU code and 1 GiB mem) from 1, 2, 4, 8. couldn't really figure out separating the containers onto different nodes so the containers are on simulated nodes.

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

## Spark roles

The client container runs the driver, which builds the job and asks the master for resources. The master assigns work to Spark workers (the simulated nodes); workers launch executors that run the training tasks. The parquet data is mounted into the client and worker containers. The driver collects test predictions to calculate metrics.

The split is created once and reused for all runs. Training data is
repartitioned to `worker count × cores per worker` because the parquet input
originally exposed only two Spark partitions. Repartitioning gives Spark
enough tasks to schedule across the configured cores. Its time is included in
`data_prep_seconds`; `training_seconds` measures the forest's `.fit()` call.
Add those two fields to estimate preparation-plus-fit time; Spark startup and
test evaluation are outside those timers.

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
scikit-learn baseline and Spark with 1, 2, 4 and 8 workers. Even rounds run
in reverse order, so drift over time shows up as a difference between rounds.
CPU model, core speeds, power state and the core pinning are appended to
`results/host_info.txt`.

Before running on a new computer:

- Check the cores with `lscpu -e=CPU,MAXMHZ`. The default pinning needs at
  least 12 logical CPUs, and assumes cores 4-11 are all the same type. If not,
  copy `random_forest/.env.example` to `random_forest/.env` and pick cores of
  the same speed for every worker and for scikit-learn.
- Keep the laptop plugged in and the power profile unchanged during the run,
  and close heavy background apps.
- Only compare timings from the same computer.

## Docker Spark Cluster

Install Docker Engine/Desktop and the Docker Compose plugin. Each container
is pinned to its own physical core with `cpuset`. Defaults (override in
`random_forest/.env`):

| container | cores | memory |
| --- | --- | --- |
| `spark-master` | 0 | 768m |
| `spark-client` (driver) | 1-2 | 2g |
| `spark-worker-1` … `spark-worker-8` | 4 … 11 | 1280m each |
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
is the slowest task's fitting time. With 50 trees, work splits unevenly past a
few workers (8 workers: 7 trees on some, 6 on others), and more than 50
workers cannot help.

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

GitHub Copilot assisted with code generation in this folder, mainly with
`run_baseline.py` and assistance with Spark and Docker. I am responsible for
reviewing and understanding the code and validating the rf results.
