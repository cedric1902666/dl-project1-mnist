# Neural Network & Deep Learning — Project 1 (MNIST)

**Author:** 蔡长霄  
**Student ID:** 23307110294

NumPy implementation of MLP and CNN for MNIST digit classification (course Project-1).

## Structure

```
codes/
├── mynn/           # Core operators & models (op.py, models.py, ...)
├── test_train.py   # Training entry
├── test_model.py   # Test-set evaluation
├── run_all_experiments.py
└── dataset/MNIST/  # Place official MNIST .gz files here (not in repo)
```

## Setup

1. Download MNIST into `codes/dataset/MNIST/` (same files as course starter):
   - `train-images-idx3-ubyte.gz`
   - `train-labels-idx1-ubyte.gz`
   - `t10k-images-idx3-ubyte.gz`
   - `t10k-labels-idx1-ubyte.gz`

2. Install dependencies:

```bash
pip install numpy matplotlib tqdm
```

## Run

```bash
cd codes

# Part A: MLP baseline
python test_train.py --model mlp --exp baseline --epochs 3

# Part B: CNN baseline
python test_train.py --model cnn --exp baseline --epochs 3 --no_plot

# Part C examples
python test_train.py --model mlp --exp momentum --epochs 3 --no_plot
python test_train.py --model mlp --exp dropout --epochs 3 --no_plot

# Test set
python test_model.py --model mlp --path best_models/mlp_baseline/best_model.pickle
```

## Implemented

- `Linear` forward/backward, `MultiCrossEntropyLoss`, `conv2D`
- `Model_MLP`, `Model_CNN`
- `MomentGD`, `MultiStepLR`, Dropout, L2 (weight decay), Early stopping

## Model weights

Trained checkpoints are **not** in this repo. See ModelScope link in the report.

## Note

CNN uses pure NumPy loops; training on CPU is slow (hours for 3 epochs). This is expected for the assignment.
