"""
Dense-model saturation of a learning-rate-sweep checkpoint, from its training-time saturation recording.

Training (train_CIFAR10.py --record_saturation 1) writes one row per epoch to
    <train_dir>/<model>_normal_<dataset>_<ts>_rf_level_<rf>_<name>.csv      (';'-separated)
with the per-layer train/eval saturation plus 'Epoch' and 'test_accuracy'. The checkpoint
    <model>_normal_<dataset>_<ts>_rf_level_<rf>_<name>_test_acc_<acc>.pth
is the best-test-accuracy epoch, so its epoch is the first one whose test_accuracy equals <acc>
(falls back to the epoch with the highest test accuracy if no row matches exactly).

The per-layer statistic (train-mode saturation, extract_layer_stat) and the layer set are the same as in the
pruned-model saturation files written by saturation_calculation.py, so dense and pruned saturation are directly
comparable; the builders apply their usual depth scaling / in- and out-of-block means to the returned values.
"""
import os
import re

import numpy as np
import pandas as pd

from diverse_pooling_plotting import extract_layer_stat

CHECKPOINT_RE = re.compile(
    r"^(?P<model>[a-z0-9]+)_normal_(?P<dataset>[a-z0-9]+)_(?P<ts>[0-9.]+)_rf_level_(?P<rf_level>\d+)_"
    r"(?P<name>.+)_test_acc_(?P<acc>[0-9.]+)\.pth$")


def training_recording_path(checkpoint_name, train_dir):
    m = CHECKPOINT_RE.match(os.path.basename(str(checkpoint_name).strip()))
    if not m:
        return None, None
    path = os.path.join(train_dir, f"{m.group('model')}_normal_{m.group('dataset')}_{m.group('ts')}_rf_level_"
                                   f"{m.group('rf_level')}_{m.group('name')}.csv")
    return path, float(m.group("acc"))


def dense_layer_saturation(checkpoint_name, train_dir):
    """
    Returns (layer_values, layer_columns, epoch, exact_match) for the checkpoint's epoch, or None if the training
    recording is missing. exact_match is False when the checkpoint accuracy was not found in test_accuracy.
    """
    path, acc = training_recording_path(checkpoint_name, train_dir)
    if path is None or not os.path.exists(path):
        return None
    df = pd.read_csv(path, delimiter=";", index_col=0)
    if "Epoch" in df.columns:
        df = df.set_index("Epoch")
    test_acc = df["test_accuracy"].astype(float)
    hit = test_acc.index[np.isclose(test_acc.values, acc, atol=1e-6)]
    exact = len(hit) > 0
    epoch = int(hit[0]) if exact else int(test_acc.idxmax())
    epoch_df, _ = extract_layer_stat(df, epoch=epoch, primary_metric=None, stat="saturation", state_mode="train")
    return epoch_df.values[0].astype(float), list(epoch_df.columns), epoch, exact
