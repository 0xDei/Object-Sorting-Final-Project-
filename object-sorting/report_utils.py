"""Shared by train.py and evaluate.py: image loading, metrics, report and figures."""
import hashlib

import numpy as np
import tensorflow as tf


def load_image(path, size=224):
    """Decode and letterbox one image exactly the way the model was trained."""
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    return tf.cast(tf.image.resize_with_pad(img, size, size), tf.float32)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def confusion_matrix(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def text_report(cm, names):
    """Accuracy, per-class precision / recall / F1, averages and confusion matrix."""
    total = int(cm.sum())
    lines = [f"Accuracy: {np.trace(cm) / max(1, total):.1%}  ({np.trace(cm)} of {total} images)", "",
             f"{'Class':<10}{'Precision':>11}{'Recall':>9}{'F1':>9}{'Images':>8}"]
    rows = []
    for i, name in enumerate(names):
        support = cm[i].sum()
        if support == 0:
            lines.append(f"{name:<10}{'-':>11}{'-':>9}{'-':>9}{0:>8}")
            continue
        p = cm[i, i] / max(1, cm[:, i].sum())
        r = cm[i, i] / support
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append((p, r, f1))
        lines.append(f"{name:<10}{p:>11.1%}{r:>9.1%}{f1:>9.1%}{support:>8}")
    if rows:
        p, r, f1 = np.mean(rows, axis=0)
        lines.append(f"{'Average':<10}{p:>11.1%}{r:>9.1%}{f1:>9.1%}{total:>8}")
    w = max(len(n) for n in names) + 2
    lines += ["", "Confusion matrix (rows = true, columns = predicted):",
              " " * w + "".join(f"{n[:8]:>9}" for n in names)]
    lines += [f"{n:<{w}}" + "".join(f"{v:>9}" for v in cm[i]) for i, n in enumerate(names)]
    return "\n".join(lines)


def plot_confusion(cm, names, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_curves(phase1, phase2, path):
    """Loss and accuracy per epoch for both phases; phase1/2 are Keras history dicts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n1 = len(phase1["loss"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        for prefix, label in (("", "training"), ("val_", "validation")):
            values = phase1[prefix + key] + phase2.get(prefix + key, [])
            ax.plot(range(1, len(values) + 1), values, marker="o", markersize=3, label=label)
        if phase2:
            ax.axvline(n1 + 0.5, color="grey", linestyle="--", label="fine-tuning starts")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
