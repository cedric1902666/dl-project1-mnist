# Run all Project-1 experiments in one process with overall + per-epoch progress bars.
# Usage:
#   cd codes
#   python -u run_all_experiments.py

import os

from tqdm import tqdm

import mynn as nn
from test_model import load_test_data
from test_train import load_mnist_data, run_experiment


EXPERIMENTS = [
    {"model": "mlp", "exp": "baseline", "epochs": 3, "title": "Part A: MLP baseline"},
    {"model": "cnn", "exp": "baseline", "epochs": 3, "title": "Part B: CNN baseline"},
    {"model": "mlp", "exp": "momentum", "epochs": 3, "title": "Part C-1: Momentum"},
    {"model": "mlp", "exp": "lr_schedule", "epochs": 3, "title": "Part C-1: LR schedule"},
    {"model": "mlp", "exp": "l2", "epochs": 3, "title": "Part C-2: L2"},
    {"model": "mlp", "exp": "dropout", "epochs": 3, "title": "Part C-2: Dropout"},
    {"model": "mlp", "exp": "early_stop", "epochs": 10, "title": "Part C-2: Early stopping"},
]

EVAL_TASKS = [
    {
        "model": "mlp",
        "path": os.path.join(os.path.dirname(__file__), "best_models", "mlp_baseline", "best_model.pickle"),
        "title": "Test: MLP baseline",
    },
    {
        "model": "cnn",
        "path": os.path.join(os.path.dirname(__file__), "best_models", "cnn_baseline", "best_model.pickle"),
        "title": "Test: CNN baseline",
    },
]


def evaluate_saved_model(model_name, model_path, test_imgs, test_labs):
    if model_name == "mlp":
        model = nn.models.Model_MLP()
    else:
        model = nn.models.Model_CNN()
    model.load_model(model_path)
    model.eval()
    logits = model(test_imgs)
    return nn.metric.accuracy(logits, test_labs)


def main():
    tqdm.write("Loading MNIST data once...")
    train_imgs, train_labs, valid_imgs, valid_labs = load_mnist_data()
    results = []

    exp_bar = tqdm(EXPERIMENTS, desc="All experiments", unit="exp", position=0)
    for cfg in exp_bar:
        title = cfg["title"]
        exp_bar.set_postfix_str(title)
        tqdm.write(f"\n>>> Start: {title} ({cfg['epochs']} epochs)")
        if cfg["model"] == "cnn":
            tqdm.write(
                ">>> CNN note: each training batch takes several seconds on CPU. "
                "Progress will move slowly; validation also shows its own progress bar."
            )

        runner, save_dir = run_experiment(
            cfg["model"],
            cfg["exp"],
            train_imgs,
            train_labs,
            valid_imgs,
            valid_labs,
            epochs=cfg["epochs"],
            save_plot=True,
            experiment_title=title,
        )

        result = {
            "title": title,
            "save_dir": save_dir,
            "best_val_acc": runner.best_score,
        }
        results.append(result)
        exp_bar.set_postfix(val=f"{runner.best_score:.3f}", last=cfg["exp"])
        tqdm.write(f">>> Done: {title} | best val acc = {runner.best_score:.5f}")

    eval_bar = tqdm(EVAL_TASKS, desc="Test evaluation", unit="task", position=0)
    test_imgs, test_labs = load_test_data()
    for task in eval_bar:
        eval_bar.set_postfix_str(task["title"])
        acc = evaluate_saved_model(task["model"], task["path"], test_imgs, test_labs)
        tqdm.write(f"{task['title']}: test acc = {acc:.5f}")

    summary_path = os.path.join(os.path.dirname(__file__), "best_models", "all_results.txt")
    os.makedirs("best_models", exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Project-1 experiment summary\n")
        f.write("=" * 40 + "\n")
        for item in results:
            f.write(f"{item['title']}: val acc = {item['best_val_acc']:.5f}\n")
            f.write(f"  saved to {item['save_dir']}\n")
    tqdm.write(f"\nSummary saved to {summary_path}")
    tqdm.write("All experiments finished.")


if __name__ == "__main__":
    main()
