"""
Step 3: Evaluate model.keras on images it never saw during training.

Usage:
    python evaluate.py                        # test images listed in results/split_manifest.csv
    python evaluate.py --data test_photos     # or a folder of NEW photos: test_photos/<class>/*.jpg

With --data, a folder whose name is not a model class (for example "other" or
"hand") is treated as non-target objects: the report counts how many of them
the live system would reject.

Output: printed report, results/test_report.txt, results/confusion_matrix.png,
results/predictions.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
import tensorflow as tf

from report_utils import (confusion_matrix, file_hash, load_image, plot_confusion,
                          text_report)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def from_manifest(path, data_dir):
    if not os.path.isfile(path):
        sys.exit(f"{path} not found. Run train.py first (it records which images are held out),\n"
                 "or test on new photos with:  python evaluate.py --data test_photos")
    with open(path, newline="", encoding="utf-8") as f:
        return [(os.path.join(data_dir, *r["path"].split("/")), r["class"])
                for r in csv.DictReader(f) if r["split"] == "test"]


def from_folder(folder):
    if not os.path.isdir(folder):
        sys.exit(f"Folder '{folder}' not found.")
    items = []
    for root, _, files in sorted(os.walk(folder)):
        rel = os.path.relpath(root, folder)
        if rel == ".":
            continue
        cls = rel.split(os.sep)[0].lower()
        items += [(os.path.join(root, f), cls) for f in sorted(files)
                  if os.path.splitext(f)[1].lower() in EXTENSIONS]
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="folder of new test photos (default: use the manifest)")
    ap.add_argument("--dataset", default="dataset", help="dataset folder used by train.py")
    ap.add_argument("--model", default="model.keras")
    ap.add_argument("--labels", default="labels.txt")
    ap.add_argument("--out", default="results")
    ap.add_argument("--conf", type=float, default=0.80,
                    help="same start-tracking threshold as classify_live.py")
    args = ap.parse_args()

    for path in (args.model, args.labels):
        if not os.path.isfile(path):
            sys.exit(f"{path} not found. Run this from the project folder.")
    with open(args.labels) as f:
        names = f.read().split()
    model = tf.keras.models.load_model(args.model)
    if model.output_shape[-1] != len(names):
        sys.exit(f"{args.model} has {model.output_shape[-1]} outputs but {args.labels} "
                 f"lists {len(names)} classes. Use the pair written by the same training run.")

    if args.data:
        items = from_folder(args.data)
        source = f"new photos in {args.data}"
    else:
        items = from_manifest(os.path.join(args.out, "split_manifest.csv"), args.dataset)
        source = "held-out test split"
        stamp = os.path.join(args.out, "model.sha256")
        if not os.path.isfile(stamp) or open(stamp).read().strip() != file_hash(args.model):
            sys.exit("This model.keras was not produced by the training run that wrote the split, so\n"
                     "these images may have been used to train it. Retrain with train.py, or use --data.")
    if not items:
        sys.exit("No test images found.")

    size = model.input_shape[1]
    images, kept, bad = [], [], []
    for path, cls in items:
        try:
            images.append(load_image(path, size))
            kept.append((path, cls))
        except (tf.errors.OpError, ValueError):
            bad.append(path)
    if bad:
        print(f"WARNING: {len(bad)} images could not be read and were left out, e.g. {bad[0]}")
    if not images:
        sys.exit("None of the test images could be read.")
    probs = model.predict(tf.stack(images), batch_size=16, verbose=0)
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    known = [i for i, (_, c) in enumerate(kept) if c in names]
    nontarget = [i for i, (_, c) in enumerate(kept) if c not in names]
    lines = [f"Evaluated on: {source}", f"Model: {args.model}", ""]
    os.makedirs(args.out, exist_ok=True)

    if known:
        y_true = np.array([names.index(kept[i][1]) for i in known])
        cm = confusion_matrix(y_true, pred[known], len(names))
        lines.append(text_report(cm, names))
        accepted = conf[known] >= args.conf
        right = (pred[known] == y_true) & accepted
        lines += ["", f"At the live threshold ({args.conf:.2f}): {accepted.sum()} of {len(known)} "
                      f"images accepted; {right.sum()} of those correct "
                      f"({right.sum() / max(1, accepted.sum()):.1%})."]
        plot_confusion(cm, names, os.path.join(args.out, "confusion_matrix.png"),
                       f"Confusion matrix (accuracy {np.trace(cm) / cm.sum():.1%})")

    if nontarget:
        # classify_live.py ignores the "other" class and anything under the threshold
        rejected = sum(1 for i in nontarget
                       if conf[i] < args.conf or names[pred[i]] in ("other", "unknown"))
        lines += ["", f"Non-target images: {rejected} of {len(nontarget)} rejected "
                      f"({rejected / len(nontarget):.1%})."]

    report = "\n".join(lines)
    print(report)
    with open(os.path.join(args.out, "test_report.txt"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    with open(os.path.join(args.out, "predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "true", "predicted", "confidence"])
        for (path, cls), p, c in zip(kept, pred, conf):
            w.writerow([path, cls, names[p], f"{c:.3f}"])
    print(f"\nSaved report, confusion matrix and predictions in {args.out}/")


if __name__ == "__main__":
    main()
