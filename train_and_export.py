"""End-to-end training & artifact generation script for NeuroDigits."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dataset.dataset_loader import load_mnist
from neural_network.model import NeuroDigitsNN
from utils.evaluation import compute_classification_report, compute_confusion_matrix
from utils.visualization import (
    generate_logo,
    plot_accuracy_curve,
    plot_confusion_matrix,
    plot_loss_curve,
)


def main() -> None:
    print("[1/5] Generating project logo...")
    logo_path = generate_logo(PROJECT_ROOT / "assets" / "logo.png")
    print(f"      Saved logo -> {logo_path}")

    print("[2/5] Loading MNIST dataset (pure Python + NumPy)...")
    (X_train, y_train), (X_test, y_test) = load_mnist(normalize=True, flatten=True)
    print(f"      Train: {X_train.shape}, Test: {X_test.shape}")

    print("[3/5] Training NeuroDigitsNN (784 -> 128 -> 10) from scratch...")
    model = NeuroDigitsNN(
        input_size=784,
        hidden_size=128,
        output_size=10,
        learning_rate=0.1,
        seed=42,
    )

    def log_epoch(epoch: int, total: int, m: dict) -> None:
        print(
            f"      Epoch {epoch:02d}/{total:02d} | "
            f"Train Loss: {m['train_loss']:.4f} | "
            f"Train Acc: {m['train_acc'] * 100:.2f}% | "
            f"Test Loss: {m['val_loss']:.4f} | "
            f"Test Acc: {m['val_acc'] * 100:.2f}% | "
            f"{m['epoch_time']:.2f}s"
        )

    history = model.train(
        X_train=X_train,
        y_train=y_train,
        epochs=15,
        batch_size=64,
        learning_rate=0.1,
        X_val=X_test,
        y_val=y_test,
        progress_callback=log_epoch,
        reset_weights=True,
    )

    print("[4/5] Evaluating on MNIST test set & saving weights...")
    test_loss, test_acc = model.evaluate(X_test, y_test)
    y_pred = model.predict(X_test)
    cm = compute_confusion_matrix(y_test, y_pred, num_classes=10)
    _, summary = compute_classification_report(cm)

    weights_path = model.save_weights(
        PROJECT_ROOT / "models" / "saved_weights.npz",
        metadata={"test_accuracy": test_acc, "test_loss": test_loss},
    )
    print(f"      Saved weights -> {weights_path}")
    print(
        f"      Final Test Accuracy: {test_acc * 100:.2f}% "
        f"({summary['total_correct']}/{summary['total_samples']}), "
        f"Macro F1: {summary['macro_f1'] * 100:.2f}%"
    )

    print("[5/5] Exporting visualizations to outputs/...")
    f_loss = plot_loss_curve(
        history["train_loss"],
        history["val_loss"],
        theme="dark",
        save_path=PROJECT_ROOT / "outputs" / "loss_curve.png",
    )
    plt.close(f_loss)

    f_acc = plot_accuracy_curve(
        history["train_acc"],
        history["val_acc"],
        theme="dark",
        save_path=PROJECT_ROOT / "outputs" / "accuracy_curve.png",
    )
    plt.close(f_acc)

    f_cm = plot_confusion_matrix(
        cm,
        theme="dark",
        save_path=PROJECT_ROOT / "outputs" / "confusion_matrix.png",
    )
    plt.close(f_cm)
    print("      All outputs generated successfully!")


if __name__ == "__main__":
    main()
