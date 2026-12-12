# Research notes

Sources actually consulted for this implementation, and what was
taken from each. URLs are the ones returned by web search during
development; nothing here is cited from memory alone, and no DOI is
given where the source page did not provide one.

## Fix & Hodges (1951) and Cover & Hart (1967) — origin and error bound

- "k-Nearest Neighbors", AI Wiki — history (Fix & Hodges' 1951 report
  *Discriminatory Analysis: Nonparametric Discrimination, Consistency
  Properties*; Cover & Hart, "Nearest Neighbor Pattern
  Classification", *IEEE Transactions on Information Theory* 13,
  pp. 21–27, 1967), the vote/average procedure, and lazy learning:
  https://aiwiki.ai/wiki/k_nearest_neighbors
- "K-nearest neighbors algorithm", Wikipedia — plurality vote for
  classification, neighbor average for regression, inverse-distance
  weighting `1/d`, and why feature normalization matters when
  features have different scales:
  https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm
- "k-Nearest Neighbors (k-NN)", CS Topics encyclopedia — distance
  definitions (Euclidean, Manhattan, Minkowski), tie handling, and
  the Cover & Hart bound (1-NN asymptotic error at most twice the
  Bayes error):
  https://cstopics.com/encyclopedia/ai-ml/supervised-learning/classification-algorithms/k-nearest-neighbors-k-nn
- "K-Nearest Neighbors", Neural Mastery AI — bias–variance role of
  `k`, `O(n·d)` brute-force query cost, boundary shape vs `k`:
  https://neuralmasteryai.com/docs/machine-learning/k-nearest-neighbors/

Taken from these: the algorithm definition itself (distances →
k smallest → vote/mean), `1/d` distance weighting, the
standardization motivation demonstrated in the demo, and the
historical framing in the README. The specific tie-breaking rule
(neighbor order by distance then training index; vote ties by
closest nearest neighbor, then smallest label) is this repo's own
documented choice, made because the sources note ties are otherwise
implementation-defined.

## API conventions compared against scikit-learn (not used)

- `sklearn.neighbors.KNeighborsClassifier` documentation
  (scikit-learn 1.4) — `weights='uniform'|'distance'` semantics
  (distance = inverse-distance weighting), Minkowski `p` with
  p=1 Manhattan / p=2 Euclidean, and the warning that
  equal-distance neighbors can make results depend on training-data
  ordering:
  https://scikit-learn.org/1.4/modules/generated/sklearn.neighbors.KNeighborsClassifier.html

Taken from it: parameter naming (`k` here vs `n_neighbors` there),
the uniform/distance weighting convention, and the equal-distance
warning — which this repo answers with explicit deterministic
tie-breaking instead of order dependence. scikit-learn is **not** a
dependency; it was read only to align conventions.

## What is deliberately not from the sources

- Cross-validation design (stratified folds, scaler refit per fold,
  ties to larger k) follows standard practice as reasoned in the
  code comments; no source above prescribes these exact choices.
- All numeric results in the README are from running this repo's
  demo on its seeded synthetic data, not from any publication.
