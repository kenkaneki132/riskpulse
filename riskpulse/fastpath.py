"""Low-latency scoring for a fitted HistGradientBoostingClassifier.

sklearn's predict_proba is built for big batches: input validation, column preprocessing and thread-pool
start-up cost ~10 ms per call, which dominates when an API scores one transaction at a time. This module
flattens all trees once. A few rows are walked in plain Python over lists (no per-call numpy overhead); a
small batch walks every (row, tree) pair level by level with vectorized numpy. Large batches still go to
sklearn, which is faster there.

The traversal mirrors sklearn's `_predict_one_from_raw_data`: the same column preprocessing (categorical
columns moved first and ordinal-encoded, unknown categories -> NaN), numeric `<=` thresholds, NaN routing,
and categorical bitsets. `compile_model` checks the result against sklearn on a sample and returns None if
they ever disagree, so a future sklearn change falls back to the slow path instead of to wrong scores.
"""

from __future__ import annotations

import numpy as np

SMALL_BATCH = 64          # above this, sklearn's multithreaded predictor wins
PY_ROWS = 32              # up to this many rows, the plain-Python walk beats vectorized numpy


def _bit(bitsets: np.ndarray, row: int, code: int) -> bool:
    return bool((int(bitsets[row, code >> 5]) >> (code & 31)) & 1)


class CompiledGBDT:
    def __init__(self, model):
        if getattr(model, "n_trees_per_iteration_", 1) != 1:
            raise ValueError("only binary classifiers are supported")
        self.n_features = model.n_features_in_

        # Column preprocessing done inside sklearn before the trees see the data.
        pre = getattr(model, "_preprocessor", None)
        if pre is not None:
            cat_mask = np.asarray(model.is_categorical_, bool)
            self.perm = np.concatenate([np.flatnonzero(cat_mask), np.flatnonzero(~cat_mask)])
            self.categories = [np.asarray(c, float) for c in pre.named_transformers_["encoder"].categories_]
        else:
            self.perm, self.categories = None, []

        trees = [it[0] for it in model._predictors]
        known, f_idx_map = model._bin_mapper.make_known_categories_bitsets()
        known = np.asarray(known, np.uint32).reshape(-1, 8)
        feature, threshold, children, leaf, value, miss_left, is_cat, cat_row = [], [], [], [], [], [], [], []
        tables = [np.zeros(256, bool)]                     # row 0: dummy for numeric nodes
        roots, offset = [], 0
        for t in trees:
            n = t.nodes
            roots.append(offset)
            bits = np.asarray(t.raw_left_cat_bitsets, np.uint32).reshape(-1, 8)
            rows = np.zeros(len(n), np.intp)
            for i in np.flatnonzero(n["is_categorical"] & ~n["is_leaf"].astype(bool)):
                f, b, ml = int(n["feature_idx"][i]), int(n["bitset_idx"][i]), bool(n["missing_go_to_left"][i])
                # left if the category is in the split's bitset; right if known; unknown -> missing direction
                tables.append(np.array([_bit(bits, b, c) or (not _bit(known, int(f_idx_map[f]), c) and ml) for c in range(256)]))
                rows[i] = len(tables) - 1
            lf = n["is_leaf"].astype(bool)
            ch = np.column_stack([n["right"], n["left"]]).astype(np.intp) + offset    # index 1 = go left
            ch[lf] = (np.flatnonzero(lf) + offset)[:, None]                               # leaves point to themselves
            feature.append(n["feature_idx"].astype(np.intp)); threshold.append(n["num_threshold"].astype(float))
            children.append(ch); leaf.append(lf); value.append(n["value"].astype(float))
            miss_left.append(n["missing_go_to_left"].astype(bool)); is_cat.append(n["is_categorical"].astype(bool) & ~lf); cat_row.append(rows)
            offset += len(n)
        self.feature, self.threshold = np.concatenate(feature), np.concatenate(threshold)
        self.children, self.leaf, self.value = np.concatenate(children), np.concatenate(leaf), np.concatenate(value)
        self.miss_left, self.is_cat, self.cat_row = np.concatenate(miss_left), np.concatenate(is_cat), np.concatenate(cat_row)
        self.cat_table = np.stack(tables)
        self.has_cat = bool(self.is_cat.any())
        self.roots = np.array(roots, np.intp)
        self.depth = int(max(t.nodes["depth"].max() for t in trees)) + 1
        self.baseline = float(np.ravel(model._baseline_prediction)[0])
        self.n_trees = len(trees)
        # Plain-list copies: for one row, a Python walk over lists beats numpy's per-call overhead.
        self._py = (self.feature.tolist(), self.threshold.tolist(), self.children[:, 1].tolist(), self.children[:, 0].tolist(),
                    self.leaf.tolist(), self.value.tolist(), self.miss_left.tolist(), self.is_cat.tolist(), self.cat_row.tolist(),
                    self.cat_table.tolist(), self.roots.tolist())
        self._perm = None if self.perm is None else self.perm.tolist()
        self._codes = [{c: i for i, c in enumerate(cats.tolist())} for cats in self.categories]

    def _raw_one(self, x) -> float:
        if self._perm is not None:
            x = [x[j] for j in self._perm]
            for k, codes in enumerate(self._codes):
                x[k] = codes.get(x[k], float("nan"))
        feat, thr, left, right, leaf, val, ml, iscat, catrow, table, roots = self._py
        total = self.baseline
        for i in roots:
            while not leaf[i]:
                v = x[feat[i]]
                if v != v:                                           # NaN
                    i = left[i] if ml[i] else right[i]
                elif iscat[i]:
                    if v < 0 or v > 255:
                        i = left[i] if ml[i] else right[i]
                    else:
                        i = left[i] if table[catrow[i]][int(v)] else right[i]
                elif v <= thr[i]:
                    i = left[i]
                else:
                    i = right[i]
            total += val[i]
        return total

    def _preprocess(self, X: np.ndarray) -> np.ndarray:
        if self.perm is None:
            return X
        X = X[:, self.perm]                                # copy, categorical columns first
        for k, cats in enumerate(self.categories):
            col = X[:, k]
            idx = np.clip(np.searchsorted(cats, col), 0, len(cats) - 1)
            X[:, k] = np.where(cats[idx] == col, idx, np.nan)
        return X

    def decision_function(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"expected shape (n, {self.n_features}), got {X.shape}")
        if len(X) <= PY_ROWS:
            return np.array([self._raw_one(r) for r in X.tolist()])
        X = self._preprocess(X)
        node = np.broadcast_to(self.roots, (len(X), self.n_trees)).copy()
        row = np.arange(len(X))[:, None]
        for _ in range(self.depth):
            x = X[row, self.feature[node]]
            go_left = x <= self.threshold[node]
            missing = np.isnan(x)
            if self.has_cat:
                cat = self.is_cat[node]
                bad = cat & ((x < 0) | (x > 255))
                missing |= bad
                codes = np.where(cat & ~missing, x, 0).astype(np.intp)
                go_left = np.where(cat, self.cat_table[self.cat_row[node], codes], go_left)
            go_left = np.where(missing, self.miss_left[node], go_left)
            nxt = self.children[node, go_left.astype(np.intp)]
            if np.array_equal(nxt, node):
                break
            node = nxt
        return self.value[node].sum(axis=1) + self.baseline

    def predict_proba(self, X) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1 - p, p])


def compile_model(model, check_X=None, atol: float = 1e-9):
    """Returns a CompiledGBDT that matches `model` on `check_X`, or None if compiling or checking fails."""
    try:
        fast = CompiledGBDT(model)
        if check_X is not None and len(check_X):
            check_X = np.asarray(check_X, float)
            for i in range(0, len(check_X), SMALL_BATCH):
                part = check_X[i:i + SMALL_BATCH]
                if not np.allclose(fast.predict_proba(part)[:, 1], model.predict_proba(part)[:, 1], rtol=0, atol=atol):
                    return None
        return fast
    except Exception:                                   # private sklearn internals moved: use the slow path
        return None
