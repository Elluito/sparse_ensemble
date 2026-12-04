┌──────────────────────────────┬─────────────────────────────────┬───────────────────────────────────────┐
│            Model             │          Pruning rates          │                 Rows                  │
├──────────────────────────────┼─────────────────────────────────┼───────────────────────────────────────┤
│ ResNet-50, ResNet-18, VGG-19 │ 0.7, 0.8, 0.9                   │ 168 per rate (4 RF × 14 lr × 3 seeds) │
├──────────────────────────────┼─────────────────────────────────┼───────────────────────────────────────┤
│ DiracNet-50                  │ 0.7, 0.8, 0.9, 0.95, 0.97, 0.99 │ 168 per rate                          │
└──────────────────────────────┴─────────────────────────────────┴───────────────────────────────────────┘

Columns:
- Same as the LR-sweep CSVs: model, RF level, lr, pruning rate, seed, checkpoint name, dense and pruned accuracy, delta, the pruned-model saturation (scaled_saturation_*) and the dense saturation at the checkpoint epoch (dense_saturation_*). The in/out-block means are filled for ResNet-50 and ResNet-18.
- Added: scaled_delta (delta / dense accuracy), and from each run's summary target_acc, target_reached, stop_epoch and stop_test_acc.

Checks:
- Every pruned and dense saturation file was found. The training epoch was matched exactly for all 672 runs, and it equals the stopping epoch for every run that reached its target.
- Runs that reached the target finished on average 0.2–0.45 points above it, and at most 1.85 points (DiracNet-50).
- dense_acc (re-measured at pruning time) differs from the training-log stop_test_acc by ±0.01 in 63 runs that reached their target. That's
  evaluation noise, not a matching problem. The 6 runs that never reached their target differ by more, up to 1.13 points.

Things to know before using it:
- 10 runs never reached their target (target_reached = False). They hit the 100-epoch limit and kept their best checkpoint, so their dense accuracy
  is below the target. Filter them out if you need exactly matched accuracy:
  - ResNet-50 RF 4 at lr 0.005 (3 seeds) and lr 0.007 (2 seeds)
  - VGG-19 RF 3 at lr 0.15 (2 seeds)
  - VGG-19 RF 4 at lr 0.1 (1 seed) and lr 0.2 (2 seeds)
- One run has no fixed-accuracy summary: ResNet-50 RF 4, lr 0.04, dense accuracy 82.39 against a target of 83.85. Its target columns are empty, but
  its accuracy and saturation are complete. It probably didn't reach the target either, and its job may have ended before writing the summary.
- Collapsed runs (pruned accuracy ≤ 11%) appear again:

| Pruning rate | ResNet-50 | ResNet-18 | VGG-19 | DiracNet-50 |
|--------------|-----------|-----------|--------|-------------|
| 0.8          | 12        | 0         | 24     | 0           |
| 0.9          | 44        | 27        | 79     | 0           |
| 0.99         | –         | –         | –      | 8           |

The builder is build_fixed_accuracy_sat_acc_pruned_combined.py. Neither it nor the CSV is committed.
