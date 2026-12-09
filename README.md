# Distributed ML Eval

Final project for CS 532: Systems for Data Science.


## How to Run

See `random_forest/README.md` for detailed instructions on how to run the random forest experiments.
See `logreg_mlp/README.md` for detailed instructions on how to run the logistic regression and MLP experiments, as well as further details on experiment setup and results.

## Folder and Files
- `random_forest`: contains all code relating to random forest experiments.
- `results`: contains the random forest related results, including experiment data and plots. For logistic regression and MLP results, please see `logreg_mlp/results`.
- `logreg_mlp`: contains all code relating to logistic regression and MLP experiments.
- `misc`: miscellaneous code written for testing or demo-runs of different components to our experiments. Can be disregarded.
- `data`: not present in repository, but is generated locally once `logreg_mlp/load_data.py` is executed. Necessary for experiments. See `logreg_mlp/README.md` for details.

## Testing
An identical 80/20 data split was used for all of the models.
Sample runs were executed first to verify that the code worked, before full training runs were executed for the experiment.
The trends in the results were within reason and matched expectations. 
Test accuracy and F1-scores matched the baseline across cluster sizes, as expected.


## Results

### Random Forest
As expected, the average training time of random forests decreased as we increased the number of nodes. Random forests parallelized particularly well, as the improvement in training time continued all the way to 16 cores.
*Note that after 10 nodes, subsequent workers were slower, which is why there was a jump in the plot between 10 and 11 cores.*
![Random Forest Fit Time vs # of Workers](results/plots/fit_time_vs_workers.png)

In general, row parallel random forests used more memory than tree-parallel random forests.
![Random Forest Memory Usage](results/plots/worker_memory.png)

Tree-parallel random forests had similar performance as the non-distributed model trained using sklearn.
The row-parallel random forests had worse accuracy and F1 scores.
![Random Forest Performance](results/plots/accuracy_f1.png)


### Logistic Regression and MLP
There was a dip in training time up until 3 nodes, then an increase.
This trend in more pronounced in the MLP, which also took longer to train overall.
![Logreg/MLP Training Time](logreg_mlp/results/plots/training_time.png)

To examine the scaling efficiency, tests were conducted on training without synchronization. 
The resulting difference in the training time indicated the time spent communicating and synchronizing, as opposed to time spent computing.
![DDP vs Nosync](logreg_mlp/results/plots/speedup.png)
![Communication Proportion Visualization](logreg_mlp/results/plots/comm_breakdown.png)

Peak memory usage was approximately the same regardless of the number of nodes.
![Logreg/MLP Memory Usage](logreg_mlp/results/plots/peak_rss.png)

The number of nodes did not impact the performance of the resulting models. 
Accuracy and F1 scores remained consistent regardless of the number of nodes used,
although MLP performed better than logistic regression in both cases, as MLP is a stronger model in general.
Without synchronization, as expected, models performed increasingly worse as the number of nodes increased, as the amount of data each node had to train with effectively decreased.
![DDP Accuracy and Macro-F1](logreg_mlp/results/plots/accuracy_f1.png)
![DDP vs Nosync Performance](logreg_mlp/results/plots/mlp_ddp_vs_nosync_quality.png)

### Summary
| Model | Macro F1 | Runtime (rounded) | Scaling/Speedup | Peak Node Memory |
| :-- | :--: | :--: | :--: | :--: |
| Logistic Regression (3 nodes) | 0.526 | 16 sec | 1.07x | 553 MB |
| Multilayer Perceptron (3 nodes) | 0.846 | 30 sec | 1.60x | 558 MB |
| Random Forest (row-parallel, 16 nodes) | 0.736 | 66 sec | 3.19x | Worker - 1178 MB<br> Driver - 1538 MB |
| Random Forest (tree-parallel, 16 nodes) | 0.844 | 6 sec | 4.32x | Worker - 672 MB<br> Driver - 830 MB |

MLP and tree-parallel random forests performed the best, in terms of macro F1 scores. Tree-parallel random forests trained the fastest, by far, but also used more memory than logistic regression and MLPs.

## AI Use

See `random_forest/README.md` and `logreg_mlp/README.md` for information regarding AI use in random forest and logistic regression/MLP parts of the project.
AI was not used otherwise in this project.