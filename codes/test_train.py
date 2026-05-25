# Train MLP/CNN on MNIST with optional Part-C experiments.
# Examples:
#   python test_train.py --model mlp --exp baseline
#   python test_train.py --model cnn --exp baseline
#   python run_all_experiments.py

import argparse
import gzip
import os
import pickle
from struct import unpack

import numpy as np

import mynn as nn

CODE_DIR = os.path.dirname(os.path.abspath(__file__))


def _mnist_file(name):
    return os.path.join(CODE_DIR, 'dataset', 'MNIST', name)


def load_mnist_data(seed=309):
    np.random.seed(seed)

    train_images_path = _mnist_file('train-images-idx3-ubyte.gz')
    train_labels_path = _mnist_file('train-labels-idx1-ubyte.gz')

    with gzip.open(train_images_path, 'rb') as f:
        f.read(16)
        train_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(-1, 28 * 28)

    with gzip.open(train_labels_path, 'rb') as f:
        f.read(8)
        train_labs = np.frombuffer(f.read(), dtype=np.uint8).copy()

    num = len(train_labs)
    idx = np.random.permutation(num)
    with open(os.path.join(CODE_DIR, 'idx.pickle'), 'wb') as f:
        pickle.dump(idx, f)

    imgs = (train_imgs.astype(np.float32, copy=False) / np.float32(255.0))
    del train_imgs
    valid_imgs = imgs[idx[:10000]]
    train_imgs = imgs[idx[10000:]]
    valid_labs = train_labs[idx[:10000]]
    train_labs = train_labs[idx[10000:]]
    del imgs, idx
    return train_imgs, train_labs, valid_imgs, valid_labs


def build_runner(model_name, exp_name, train_labs):
    lr = 0.06
    dropout_p = 0.0
    lambda_list = None
    optimizer_name = 'sgd'
    scheduler = None
    early_stopping_patience = None
    save_dir = os.path.join(CODE_DIR, 'best_models')

    if model_name == 'mlp':
        model = nn.models.Model_MLP([784, 600, 10], 'ReLU', lambda_list=lambda_list, dropout_p=dropout_p)
    else:
        model = nn.models.Model_CNN(lambda_list=lambda_list, dropout_p=dropout_p)

    if exp_name == 'baseline':
        save_dir = os.path.join(CODE_DIR, 'best_models', f'{model_name}_baseline')

    elif exp_name == 'momentum':
        optimizer_name = 'momentum'
        save_dir = os.path.join(CODE_DIR, 'best_models', 'mlp_momentum')

    elif exp_name == 'lr_schedule':
        scheduler = nn.lr_scheduler.MultiStepLR(optimizer=None, milestones=[480, 1440, 2400], gamma=0.5)
        save_dir = os.path.join(CODE_DIR, 'best_models', 'mlp_lr_schedule')

    elif exp_name == 'l2':
        if model_name == 'mlp':
            model = nn.models.Model_MLP([784, 600, 10], 'ReLU', lambda_list=[1e-4, 1e-4], dropout_p=0.0)
        else:
            model = nn.models.Model_CNN(lambda_list=[1e-4, 1e-4, 1e-4], dropout_p=0.0)
        save_dir = os.path.join(CODE_DIR, 'best_models', f'{model_name}_l2')

    elif exp_name == 'dropout':
        dropout_p = 0.3
        if model_name == 'mlp':
            model = nn.models.Model_MLP([784, 600, 10], 'ReLU', dropout_p=dropout_p)
        else:
            model = nn.models.Model_CNN(dropout_p=dropout_p)
        save_dir = os.path.join(CODE_DIR, 'best_models', f'{model_name}_dropout')

    elif exp_name == 'early_stop':
        early_stopping_patience = 2
        save_dir = os.path.join(CODE_DIR, 'best_models', 'mlp_early_stop')

    if optimizer_name == 'momentum':
        optimizer = nn.optimizer.MomentGD(init_lr=lr, model=model, mu=0.9)
    else:
        optimizer = nn.optimizer.SGD(init_lr=lr, model=model)

    if scheduler is not None:
        scheduler.optimizer = optimizer

    loss_fn = nn.op.MultiCrossEntropyLoss(model=model, max_classes=train_labs.max() + 1)
    runner = nn.runner.RunnerM(model, optimizer, nn.metric.accuracy, loss_fn, scheduler=scheduler, batch_size=32)
    return runner, save_dir, early_stopping_patience


def run_experiment(
    model_name,
    exp_name,
    train_imgs,
    train_labs,
    valid_imgs,
    valid_labs,
    epochs=3,
    log_iters=100,
    eval_interval=None,
    save_plot=False,
    experiment_title=None,
):
    runner, save_dir, early_stopping_patience = build_runner(model_name, exp_name, train_labs)

    if eval_interval is None:
        eval_interval = 500 if model_name == 'cnn' else 1

    os.makedirs(save_dir, exist_ok=True)
    runner.train(
        [train_imgs, train_labs],
        [valid_imgs, valid_labs],
        num_epochs=epochs,
        log_iters=log_iters,
        save_dir=save_dir,
        early_stopping_patience=early_stopping_patience,
        eval_interval=eval_interval,
        experiment_title=experiment_title,
    )

    if save_plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from draw_tools.plot import plot

        fig, axes = plt.subplots(1, 2)
        axes.reshape(-1)
        fig.set_tight_layout(True)
        plot(runner, axes)
        fig_path = os.path.join(save_dir, 'learning_curve.png')
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    return runner, save_dir


def main():
    parser = argparse.ArgumentParser(description='Train MLP/CNN on MNIST')
    parser.add_argument('--model', choices=['mlp', 'cnn'], default='mlp')
    parser.add_argument('--exp', choices=['baseline', 'momentum', 'lr_schedule', 'l2', 'dropout', 'early_stop'], default='baseline')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--log_iters', type=int, default=100)
    parser.add_argument('--eval_interval', type=int, default=None,
                        help='Validate every N iterations (default: 1 for MLP, 200 for CNN)')
    parser.add_argument('--no_plot', action='store_true')
    args = parser.parse_args()

    train_imgs, train_labs, valid_imgs, valid_labs = load_mnist_data()
    runner, save_dir = run_experiment(
        args.model,
        args.exp,
        train_imgs,
        train_labs,
        valid_imgs,
        valid_labs,
        epochs=args.epochs,
        log_iters=args.log_iters,
        eval_interval=args.eval_interval,
        save_plot=not args.no_plot,
        experiment_title=f"{args.model}/{args.exp}",
    )

    print(f"Best validation accuracy: {runner.best_score:.5f}")
    print(f"Model saved to: {save_dir}")

    if not args.no_plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from draw_tools.plot import plot

        fig_path = os.path.join(save_dir, 'learning_curve.png')
        print(f"Learning curve saved to: {fig_path}")
        _, axes = plt.subplots(1, 2)
        axes.reshape(-1)
        _.set_tight_layout(1)
        plot(runner, axes)
        plt.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()


if __name__ == '__main__':
    main()
