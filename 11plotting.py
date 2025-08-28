import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def plot_di_logs(csv_file, out_png, title, ylim=(0, 1.25)):
    df = pd.read_csv(csv_file)
    epochs = np.arange(1, len(df) + 1)

    di = df["di_dark_light"].values
    ctrl_di = df["control_di"].values
    loss = df["train_loss"].values

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # left-axis: tone/control DI
    ax1.plot(epochs, di, "r-", marker="o", ms=3, label="Tone DI")
    ax1.plot(epochs, ctrl_di, "b-", marker="^", ms=3, label="Control DI")
    ax1.axhline(0.8, color="k", ls="--", lw=1)
    ax1.axhline(1.2, color="k", ls="--", lw=1)
    ax1.text(5, 0.82, "Unbias DI")
    ax1.text(5, 0.78, "Biased DI")
    ax1.text(5, 1.22, "Biased DI")
    ax1.text(5, 1.18, "Unbias DI")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Disparate Impact")
    ax1.set_ylim(ylim)

    # right-axis: training loss
    ax2 = ax1.twinx()
    ax2.plot(epochs, loss, "g-", marker="s", ms=3, label="Train Loss")
    ax2.set_ylabel("Loss")
    ax2.set_ylim(ylim)

    # combined legend
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower left")

    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# balanced
plot_di_logs(
    csv_file="balanced_custom_cnn_custom_cnn_train_logs.csv",
    out_png="balanced_custom_cnn_di_loss_nosmooth.png",
    title="Balanced – Custom CNN: Loss & DI",
    ylim=(0, 1.25),
)

# imbalanced
plot_di_logs(
    csv_file="imbalanced_custom_cnn_custom_cnn_train_logs.csv",
    out_png="imbalanced_custom_cnn_di_loss_nosmooth.png",
    title="Imbalanced – Custom CNN: Loss & DI",
    ylim=(0, 1.25),
)

print("Figures saved.")
