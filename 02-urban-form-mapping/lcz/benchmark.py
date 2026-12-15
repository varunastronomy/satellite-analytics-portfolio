"""Fit three sensor ablations and evaluate untouched whole cities."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, log_loss, precision_recall_fscore_support)

from .features import CLASS_CODES, CLASS_NAMES, MODES
from .model import matrix, probabilities

LABELS = np.arange(len(CLASS_NAMES))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def confidence_policy(evaluation_model, features, labels):
    raw = evaluation_model.predict_proba(features)
    log_prob = np.log(np.clip(raw, 1e-9, 1))
    fit = minimize_scalar(lambda t: log_loss(labels, softmax(log_prob / t, axis=1), labels=LABELS),
                          bounds=(0.3, 4.0), method="bounded", options={"xatol": 1e-5})
    values = softmax(log_prob / fit.x, axis=1)
    cutoff = float(np.quantile(values.max(axis=1), 0.25))
    return {"temperature": float(fit.x), "cutoff": cutoff, "calibration_target_coverage": 0.75}


def summary(y, prob, cutoff):
    predicted = prob.argmax(axis=1)
    accepted = prob.max(axis=1) >= cutoff
    counts = int(accepted.sum())
    return {
        "samples": len(y), "accuracy": float(accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "negative_log_likelihood": float(log_loss(y, prob, labels=LABELS)),
        "coverage": float(accepted.mean()), "accepted_samples": counts,
        "accepted_accuracy": float(accuracy_score(y[accepted], predicted[accepted])) if counts else None,
        "accepted_macro_f1": float(f1_score(y[accepted], predicted[accepted], labels=LABELS,
                                         average="macro", zero_division=0)) if counts else None,
    }


def class_metrics(label, prediction):
    precision, recall, f1, support = precision_recall_fscore_support(
        label, prediction, labels=LABELS, zero_division=0
    )
    return [{"code": code, "class": name, "precision": float(p), "recall": float(r),
             "f1": float(f), "support": int(n)}
            for code, name, p, r, f, n in zip(CLASS_CODES, CLASS_NAMES, precision, recall, f1,
                                               support, strict=True)]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with np.load(args.features, allow_pickle=False) as input_file:
        data = {key: input_file[key] for key in input_file.files}
    train, val, test = (data["split"] == split for split in ("train", "validation", "test"))
    groups = {part: sorted(set(data["city"][mask])) for part, mask in
              (("train", train), ("validation", val), ("test", test))}
    if any(set(groups[a]) & set(groups[b]) for a, b in
           (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Split contains overlapping cities")
    labels = data["label"]
    if set(labels[train]) != set(LABELS):
        raise ValueError("Training split must contain all 17 classes")
    bundle = {"version": 1, "models": {}, "policy": {}}
    score = {"data_sha256": file_hash(args.features), "splits": {
        part: {"cities": cities, "samples": int(np.count_nonzero(data["split"] == part)),
               "class_counts": dict(sorted(Counter(map(int, labels[data["split"] == part])).items()))}
        for part, cities in groups.items()
    }, "models": {}}
    predicted_report = {}
    for mode in MODES:
        start = perf_counter()
        x = matrix(mode, data["radar"], data["optical"])
        estimator = ExtraTreesClassifier(n_estimators=180, min_samples_leaf=2, max_leaf_nodes=2600,
                                         max_features=0.60, class_weight="balanced", bootstrap=False,
                                         n_jobs=args.threads, random_state=29)
        estimator.fit(x[train], labels[train])
        elapsed = perf_counter() - start
        estimator.n_jobs = 1
        policy = confidence_policy(estimator, x[val], labels[val])
        held = probabilities(estimator, x[test], policy["temperature"])
        fitted = probabilities(estimator, x[val], policy["temperature"])
        stats = summary(labels[test], held, policy["cutoff"])
        guess = held.argmax(axis=1)
        score["models"][mode] = {
            "training_seconds": round(elapsed, 3), "policy": policy, "test": stats,
            "validation": summary(labels[val], fitted, policy["cutoff"]),
            "classes": class_metrics(labels[test], guess),
            "confusion": confusion_matrix(labels[test], guess, labels=LABELS).tolist(),
            "city_accuracy": {
                name: float(np.mean(guess[data["city"][test] == name] == labels[test][data["city"][test] == name]))
                for name in groups["test"]
            },
        }
        bundle["models"][mode] = estimator
        bundle["policy"][mode] = policy
        predicted_report[mode] = (guess, held.max(axis=1), held.max(axis=1) >= policy["cutoff"])
        print(f"{mode}: macro-F1={stats['macro_f1']:.3f}, accuracy={stats['accuracy']:.3f}, "
              f"coverage={stats['coverage']:.3f}, fit={elapsed:.1f}s", flush=True)
    score["missing_optical"] = {
        "method": "Withheld Sentinel-2 for every same test patch and routed all to radar",
        "samples": int(test.sum()), "radar": score["models"]["radar"]["test"],
        "accuracy_change_vs_fusion": (score["models"]["radar"]["test"]["accuracy"]
                                      - score["models"]["fusion"]["test"]["accuracy"]),
    }
    path = args.output / "urban-form.joblib"
    joblib.dump(bundle, path, compress=3)
    score["weights_sha256"] = file_hash(path)
    write(args.output / "metrics.json", score)
    with (args.output / "test_predictions.csv").open("w", newline="") as stream:
        table = csv.writer(stream, lineterminator="\n")
        table.writerow(["source_id", "city", "label", "lon", "lat"] +
                       [f"{mode}_{key}" for mode in MODES for key in ("class", "score", "accepted")])
        for seen, row in enumerate(np.flatnonzero(test)):
            table.writerow([data[key][row] for key in ("id", "city", "label", "lon", "lat")] +
                           [value[seen] for mode in MODES for value in predicted_report[mode]])


if __name__ == "__main__":
    main()
