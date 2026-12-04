"""
One CSV with every fixed-accuracy run (train_CIFAR10.py --experiment 5: trained with lr > 0.003 until the test accuracy
reaches the lr = 0.003 dense accuracy of its model and RF level), for the 4 models and every pruning rate
(0.7 / 0.8 / 0.9; DiracNet-50 also 0.95 / 0.97 / 0.99). One row per run (checkpoint) and pruning rate.

Inputs, all in fixed_accuracy_experiments_results/:
  RF_<model>_<rf>_cifar10_<pr>_lr_<lr>_fixed_accuracy_no_ffcv_global_one_shot_summary.csv
      Name, Dense Accuracy, Pruned Accuracy (one row per seed; prune_models.py glob order)
  <model>_<rf>_cifar10_lr_<lr>_fixed_accuracy_no_ffcv_pr_<pr>_saturation_trained_seed_<i>.csv
      saturation of the pruned (BN-recalibrated) model, seed i = same glob order as the summary
  <model>_normal_cifar10_<ts>_rf_level_<rf>_lr_<lr>_fixed_accuracy_no_ffcv.csv
      training-time saturation recording (one row per epoch) -> dense saturation at the checkpoint epoch
  <model>_normal_cifar10_<ts>_rf_level_<rf>_lr_<lr>_fixed_accuracy_no_ffcv_fixed_accuracy_summary.csv
      target accuracy, whether it was reached, stopping epoch

Columns follow the learning-rate-sweep CSVs (scaled_saturation_* = pruned model, dense_saturation_* = dense model at
the checkpoint epoch; in-/out-of-block means for resnet50 and resnet18), plus the fixed-accuracy columns.
delta = dense_acc - pruned_acc (one-shot, no BN recalibration); scaled_delta = delta / dense_acc.

Output: fixe_accuracy_sat_acc_pruned_all_models.csv
"""
import glob
import os
import re

import numpy as np
import pandas as pd

from diverse_pooling_plotting import (extract_layer_stat, depth_scaled_saturation, in_block_layers_index,
                                      out_of_block_layer_index)
from dense_saturation_utils import dense_layer_saturation, CHECKPOINT_RE

RESULTS_DIR = "fixed_accuracy_experiments_results"
OUT = "fixe_accuracy_sat_acc_pruned_all_models.csv"

ONE_SHOT_RE = re.compile(
    r"^RF_(?P<model>resnet50|resnet18|vgg19|diracnet50)_(?P<rf_level>\d+)_(?P<dataset>[a-z0-9]+)_(?P<pr>0\.\d+)"
    r"_lr_(?P<lr>[0-9.]+)_fixed_accuracy_no_ffcv_global_one_shot_summary\.csv$")
SATURATION_NAME = "{model}_{rf_level}_{dataset}_lr_{lr}_fixed_accuracy_no_ffcv_pr_{pr}_saturation_trained_seed_{seed}.csv"
R18_IN_BLOCK_RE = re.compile(r"layer\d+-\d+-conv1$")
R18_OUT_BLOCK_RE = re.compile(r"(layer\d+-\d+-(conv2|shortcut-0)|_conv1)$")


def scaled_stats(values, columns, model):
    """Mean depth-scaled saturation, plus in-/out-of-block means (resnet50: ResNet-50 sweep split; resnet18: BasicBlock
    split of the DiracNet-50 / ResNet-18 sweep). Same definitions as the two learning-rate-sweep builders."""
    n = len(values)
    overall = float(np.mean(depth_scaled_saturation(values)))
    if model == "resnet50":
        return (overall, float(np.mean(depth_scaled_saturation(values[in_block_layers_index]))),
                float(np.mean(depth_scaled_saturation(values[out_of_block_layer_index]))), n)
    if model == "resnet18":
        in_idx = np.array([i for i, c in enumerate(columns) if R18_IN_BLOCK_RE.search(c)])
        out_idx = np.array([i for i, c in enumerate(columns) if R18_OUT_BLOCK_RE.search(c) and i not in in_idx])
        return (overall, float(np.mean(depth_scaled_saturation(values[in_idx], in_idx, n))),
                float(np.mean(depth_scaled_saturation(values[out_idx], out_idx, n))), n)
    return overall, None, None, n


def pruned_saturation(path, model):
    df = pd.read_csv(path, delimiter=";", index_col=0)
    epoch_df, _ = extract_layer_stat(df, epoch=df.index.max(), primary_metric=None, stat="saturation", state_mode="train")
    acc = float(df["test accuracy"].iloc[-1]) if "test accuracy" in df.columns else None
    return (*scaled_stats(epoch_df.values[0].astype(float), list(epoch_df.columns), model), acc)


def fixed_accuracy_summary(checkpoint_name):
    m = CHECKPOINT_RE.match(os.path.basename(checkpoint_name))
    path = os.path.join(RESULTS_DIR, f"{m.group('model')}_normal_{m.group('dataset')}_{m.group('ts')}_rf_level_"
                                     f"{m.group('rf_level')}_{m.group('name')}_fixed_accuracy_summary.csv")
    if not os.path.exists(path):
        return {}
    s = pd.read_csv(path).iloc[0]
    return {"target_acc": float(s["target_acc"]), "target_reached": bool(s["reached"]), "stop_epoch": int(s["stop_epoch"]),
            "stop_test_acc": float(s["stop_test_acc"])}


def main():
    rows, missing = [], {"pruned saturation": [], "dense saturation": [], "fixed-accuracy summary": []}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "RF_*_global_one_shot_summary.csv"))):
        m = ONE_SHOT_RE.match(os.path.basename(path))
        if not m:
            continue
        model, rf, dataset, pr, lr = m.group("model"), int(m.group("rf_level")), m.group("dataset"), m.group("pr"), m.group("lr")
        for seed, row in enumerate(pd.read_csv(path).to_dict("records")):
            name = row["Name"].strip()
            rec = {"model": model, "dataset": dataset, "rf_level": rf, "lr": float(lr), "pruning_rate": float(pr),
                   "seed": seed, "name": name, "dense_acc": row["Dense Accuracy"], "pruned_acc": row["Pruned Accuracy"],
                   "delta": row["Dense Accuracy"] - row["Pruned Accuracy"],
                   "scaled_delta": (row["Dense Accuracy"] - row["Pruned Accuracy"]) / row["Dense Accuracy"]}
            sat_path = os.path.join(RESULTS_DIR, SATURATION_NAME.format(model=model, rf_level=rf, dataset=dataset, lr=lr, pr=pr, seed=seed))
            if os.path.exists(sat_path):
                o, i, u, n, acc = pruned_saturation(sat_path, model)
                rec.update(scaled_saturation_mean=o, scaled_saturation_inblock_mean=i, scaled_saturation_outblock_mean=u,
                           n_layers=n, bn_recalibrated_pruned_acc=acc)
            else:
                missing["pruned saturation"].append(sat_path)
            dense = dense_layer_saturation(name, RESULTS_DIR)
            if dense is not None:
                o, i, u, _ = scaled_stats(dense[0], dense[1], model)
                rec.update(dense_saturation_mean=o, dense_saturation_inblock_mean=i, dense_saturation_outblock_mean=u,
                           dense_checkpoint_epoch=dense[2], dense_epoch_exact_match=dense[3])
            else:
                missing["dense saturation"].append(name)
            fa = fixed_accuracy_summary(name)
            if not fa:
                missing["fixed-accuracy summary"].append(name)
            rec.update(fa)
            rows.append(rec)

    cols = ["model", "dataset", "rf_level", "lr", "pruning_rate", "seed", "name", "target_acc", "target_reached",
            "stop_epoch", "stop_test_acc", "dense_acc", "pruned_acc", "delta", "scaled_delta", "scaled_saturation_mean",
            "scaled_saturation_inblock_mean", "scaled_saturation_outblock_mean", "n_layers", "bn_recalibrated_pruned_acc",
            "dense_saturation_mean", "dense_saturation_inblock_mean", "dense_saturation_outblock_mean",
            "dense_checkpoint_epoch", "dense_epoch_exact_match"]
    df = pd.DataFrame(rows).reindex(columns=cols).sort_values(["model", "pruning_rate", "rf_level", "lr", "seed"]).reset_index(drop=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT}: {df.shape}")
    for k, v in missing.items():
        print(f"missing {k}: {len(set(v))}" + "".join(f"\n   {x}" for x in sorted(set(v))[:10]))
    return df


if __name__ == "__main__":
    main()
