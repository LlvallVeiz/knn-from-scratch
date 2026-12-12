# knn-from-scratch

K-nearest neighbors (KNN) classifier and regressor implemented from
first principles in Python. NumPy is used only as an array container —
distances, neighbor search, voting, standardization, cross-validation,
and metrics are all written by hand in this repo. No scikit-learn, no
ML library.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## Background / theory

KNN is a **lazy, instance-based** learner: `fit()` stores the training
set and does no other work. To predict a query point `x`:

1. Compute the distance from `x` to every training point.
2. Take the `k` smallest distances — the neighborhood `N_k(x)`.
3. Classification: plurality vote of the neighbors' labels.
   Regression: mean of the neighbors' values.
   Optionally each neighbor votes with weight `1/d`, so closer
   neighbors count more (inverse-distance weighting).

That is the entire algorithm, which makes its behavior easy to reason
about:

- **k controls the bias–variance trade-off.** `k=1` copies the single
  nearest label (training accuracy is trivially 100%, the boundary
  wraps around individual points). Large `k` smooths the boundary but
  can wash out real local structure. There is no closed-form best `k`;
  this repo picks it by stratified cross-validation.
- **Scale decides what "near" means.** Distances add up per-feature
  differences, so a feature measured in thousands dominates one
  measured in fractions. The demo makes this concrete: feature 2 is
  scaled ×8, and standardizing (z-scores fitted on the training set
  only) lifts k=5 test accuracy from 0.8600 to 0.9000.
- **The metric is a modeling choice.** Euclidean (L2), Manhattan
  (L1), general Minkowski (`p`), and cosine distance are all
  implemented; cosine compares direction only and is undefined for
  the zero vector, which raises instead of guessing.
- **Prediction is the expensive part.** Brute-force query cost is
  `O(n·d)` and the whole training set stays in memory — the reverse
  of parametric models. No KD-tree/ball-tree acceleration here; the
  brute-force definition is the point of the lab.

Historical note: the rule goes back to Fix & Hodges (1951), and
Cover & Hart (1967) proved the 1-NN error is asymptotically at most
twice the Bayes error. Sources are in
[`docs/RESEARCH.md`](docs/RESEARCH.md).

## What's inside

- Distances: Euclidean, Manhattan, Minkowski (any `p > 0`), cosine
- `StandardScaler` (population std, constant-feature safe)
- `KNNClassifier` (uniform / distance-weighted voting, vote-share
  `predict_proba`) and `KNNRegressor` (uniform / weighted mean)
- Deterministic tie-breaking, documented in `knn_lab/model.py`:
  neighbors ordered by (distance, training index); vote ties go to
  the class with the closest nearest neighbor, then smallest label;
  zero-distance neighbors are the only voters under distance weights
- Stratified k-fold cross-validation and `select_k` (scaler refit
  inside each fold to avoid leakage; CV ties go to the larger `k`)
- Decision-boundary grid export to CSV + ASCII map
- Metrics: accuracy, confusion matrix, precision/recall/F1, MAE,
  RMSE, R²
- CLI demo on seeded synthetic data (overlapping blobs + sine
  regression)

## How to run

Requires Python ≥ 3.10 and NumPy. Tests use pytest.

```sh
pip install numpy pytest   # only dependencies
python -m pytest -q        # 21 tests
python -m knn_lab all      # classify + regress + boundary demos
python -m knn_lab classify # just the classification demo
python examples/demo.py    # same as `all`, from anywhere
```

## Example output (real run)

Captured from an actual run; full transcript in
[`examples/output.txt`](examples/output.txt), boundary grid in
[`examples/decision_boundary.csv`](examples/decision_boundary.csv)
(41×41 grid, 1681 rows + header).

Classification — two overlapping Gaussian blobs, seed 42,
train 150 / test 50, feature 2 scaled ×8 in the raw data:

```
k=5 raw features        test accuracy = 0.8600
k=5 standardized        test accuracy = 0.9000
5-fold CV on train (standardized inside each fold):
  k=1   cv accuracy = 0.8400
  k=3   cv accuracy = 0.8533
  k=5   cv accuracy = 0.8667
  k=7   cv accuracy = 0.8800
  k=9   cv accuracy = 0.8600
  k=11  cv accuracy = 0.8667
  k=15  cv accuracy = 0.8733
  k=21  cv accuracy = 0.8867  <- best
final k=21 standardized  test accuracy = 0.8800
confusion matrix (rows=true, cols=pred):
[[22  3]
 [ 3 22]]
class 1: precision=0.8800 recall=0.8800 f1=0.8800
```

Honest reading: CV picked k=21, yet on this particular test split
k=5 standardized scored higher (0.9000 vs 0.8800). That is normal —
CV estimates expected accuracy over resamples, a single 50-point test
set is noisy, and the CV curve here is fairly flat (0.8400–0.8867).
The standardization gain (0.8600 → 0.9000 at the same k=5) is the
robust effect in this demo.

Regression — `y = sin(x) + noise`, seed 7, train 90 / test 30:

```
  k=1   MAE=0.1440 RMSE=0.1928 R2=0.9254
  k=3   MAE=0.1347 RMSE=0.1700 R2=0.9420
  k=5   MAE=0.1345 RMSE=0.1680 R2=0.9433
  k=9   MAE=0.1338 RMSE=0.1812 R2=0.9341
  k=15  MAE=0.1383 RMSE=0.1944 R2=0.9242
```

Decision boundary (k=21, standardized space, `#` = class 1) is a
near-vertical split, as expected: the blob centers differ only in
feature 1. The full grid is in the CSV; an ASCII map prints in the
demo.

## Project structure

```
knn_lab/distances.py   Euclidean / Manhattan / Minkowski / cosine, pairwise matrix
knn_lab/scaler.py      StandardScaler (z-scores)
knn_lab/model.py       KNNClassifier + KNNRegressor, tie-breaking rules
knn_lab/data.py        seeded synthetic blobs / sine, train-test split
knn_lab/metrics.py     accuracy, confusion, precision/recall/F1, MAE/RMSE/R2
knn_lab/selection.py   stratified folds, cross-validation, select_k, boundary grid
knn_lab/cli.py         demo CLI (classify / regress / boundary / all)
tests/                 21 pytest tests, hand-checked values
examples/              demo.py, captured output.txt, decision_boundary.csv
docs/RESEARCH.md       sources consulted and what was taken from each
```

## Design decisions

- **Brute force only.** Neighbor search is the literal definition;
  tree-based acceleration (KD-tree, ball tree) is out of scope.
- **Deterministic everything.** Seeded data, seeded folds, and
  explicit tie-breaking, so every number in this README reproduces
  exactly. (Some libraries let equal-distance neighbor order depend
  on training-data ordering; here the rule is stated and tested.)
- **Scaler inside CV folds.** Fitting standardization on all data
  before CV would leak fold statistics into the estimate.
- **CV ties go to the larger k** — smoother boundary, lower variance
  when the evidence is equal.
- **`predict_proba` is a vote share**, not a calibrated probability.

## Limitations

- `O(n·d)` per query and the full training set in memory; not suited
  to large datasets or high dimensions (distances concentrate as
  dimension grows — the curse of dimensionality).
- Numeric features only; no categorical handling, no missing values.
- No learned metric / feature weighting — scaling is the only lever.
- Synthetic demo data only; the overlapping-blob numbers say nothing
  about any real-world task.

## License

MIT — see [LICENSE](LICENSE).
