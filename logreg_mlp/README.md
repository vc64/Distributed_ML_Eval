# Logistic Regression and MLP

## Description

This subdirectory contains all code relating to the Logistic Regression and Multi-layer Perceptron (MLP) experiments, where both models were tested in a distributed setting as the number of nodes increased. A varying number of nodes were used, starting from 1 node and going up to 16 nodes. Runtime, test accuracy, and other metrics were measured across different node counts, and visualized in plots under the results folder.

## Models
Logistic Regression and MLP were implemented as torch modules. Logistic Regression was implemented as a single linear layer, as the nonlinearity at the end is accounted for during training when we use cross entropy as our loss function. The MLP was implemented to allow for any number of hidden layers, but we only experimented with shallow (2 layer) MLPs with varying numbers of parameters. ReLU nonlinearities were used in-between linear layers.

## Torch Distributed
In order to run these models in a distributed manner, we used torch distributed. By wrapping our models with DDP (Distributed Data Parallel), we were able to scale our models across multiple nodes in a distributed manner. When performing training, each node runs the same training process, just with a subset of the data. The gradients from each of these subsets of data are then collected and averaged, and this combined gradient is used to update the model on each worker node. While there is no separate driver node in this setup, worker node 0 does take on minor additional synchronization tasks.

## Hyperparameter tuning
Both models were first trained locally using hyperparam.py to tune hyperparameters like learning rate, weight decay, batch size, etc. For logistic regression, models were trained with 15 epochs, as these models converged faster than the MLPs, which we trained over 20 epochs.

While hyperparameter tuning found good hyperparameters for both models, some parameters were dropped after tuning showed that they did not have much influence on the models. For instance, the best weight decay we found was 0, so no weight decay was performed in our experiments for either model. Batch size did not make significant changes in accuracy or macro F1, and we later ended up using different batch sizes depending on the total number of worker nodes in that experiment, opting to fix the global batch size across all nodes rather than the local per-node batch size. 

Unsuprisingly, we found that the MLP architecture we tried that had the most parameters (256 first layer, 128 second layer) performed the best. To balance performance with training time, we did not pursue any architectures with more parameters than this setting. We found that Logistic Regression performed best with a learning rate of 0.05, while MLP performed best with a learning rate of 0.003.

## Files
- `load_data.py`: loads Covertype dataset via sklearn.datasets. Preprocesses by scaling numerical features and converting all features to np.float32. Labels are stored as np.int64. Splits dataset into 80/20 train-test split.
- `load_data_util.py`: helper class and function for building dataloader from .npy files for distributed setting.
- `models.py`: defines custom torch modules for Logistic Regression and MLP models.
- `hyperparam.py`: script for training Logistic Regression and MLP models locally using GPU. Performs hyperparameter tuning by training locally in a non-distributed setting. Uses 85/15 train-validation split to perform hyperparameter tuning across parameters like learning rate, weight decay, and batch size. Exports results to `tuning_results.csv`.
- `train_distributed.py`: main script for running and training models in distributed setting. Sets up distributed by initializing process group with specific world_size (number of workers). Wraps models with DDP from torch.distributed and performs training. Includes option to run without synchronization across workers to collect data when workers cannot communicate.
- `run_experiment.py`: Main script for setting up and running experiments. Sets up experiment by creating a docker compose file for each experiment being ran. Runs experiment by executing docker command, starting up docker containers and running training across nodes. Records results to specified results file path.
- `plot_results.py`: Various functions for plotting the results produced from experiments. Plots visualize runtime, accuracy/macro F1 score, peak memory usage, etc. over increasing worker node counts.
- `Dockerfile`: specifies experiment setup per container and runs train_distributed.py.
- `docker-compose.exp.yml`: the temporary per-experiment docker compose file, specifying node resources and other configurations.
- `requirements.docker.txt`: short requirements file to specify what dependencies each node needs to run the distributed training script.
- `results`: folder of experiment results (in CSVs) along with subdirectory of plots that visualize said results.

## Running the experiments

To run the experiments, first download the data using `load_data.py`. This can be done by running `python logreg_mlp/load_data.py` from the main repository folder.

Once the data folder has been created and the train/test data has been downloaded as .npy files, run the experiment using `python run_experiment.py`. Configure the results file that the results are written to by modifying the `RESULTS_FILE` variable on line 16.

For the no_sync experiment, add the `--no-sync` flag to the command, i.e. `python run_experiment.py --no-sync`. To specify how many trials to run the experiment, use `--trials N` (for N trials), i.e. `python run_experiment.py --trials 1` would run the experiment for 1 trial.

## AI use

Google Gemini Neon was used to help write some of the code in `hyperparam.py`, `train_distributed.py`, `run_experiment.py`, and `plot_results.py`. All other files were written by hand, with help from online documentation and resources (including AI-generated resources) on topics we were less familiar with. Documentation (including this README) was written without the help of AI.