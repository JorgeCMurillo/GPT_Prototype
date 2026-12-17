"""Cross-validated combinations of the same cues, with no raw text features."""
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text
from .heuristic_solvability import RULES


def predict(rows, decisions, seed, *, features=RULES, split_groups=None):
    # Encode preferences as contrasts. Train on both option orders, then score
    # an example and its mirror to prevent exploiting the canonical gold order.
    x = np.array([[d[k][i] or 0 for k in features] for d in decisions for i in (0, 1)])
    scenes = np.repeat([r["scenario_group_id"] for r in rows], 2)
    groups = scenes if split_groups is None else np.repeat(split_groups, 2)
    counts = Counter(scenes)
    weights = np.array([1 / counts[s] for s in scenes])
    out = {name: np.zeros(len(x), dtype=int) for name in ("logistic", "tree")}
    folds = np.full(len(x), -1)
    descriptions = []
    for fold, (train, test) in enumerate(GroupKFold(min(5, len(set(groups)))).split(x, groups=groups)):
        assert not set(groups[train]) & set(groups[test])
        folds[test] = fold
        data = np.concatenate([x[train], -x[train]])
        y = np.repeat([1, 0], len(train))
        w = np.tile(weights[train] / weights[train].mean(), 2)
        models = {
            "logistic": LogisticRegression(random_state=seed, fit_intercept=False, max_iter=500),
            "tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=8, random_state=seed),
        }
        for name, model in models.items():
            model.fit(data, y, sample_weight=w)
            diff = model.predict_proba(x[test])[:, 1] - model.predict_proba(-x[test])[:, 1]
            out[name][test] = np.where(abs(diff) < 1e-10, 0, np.sign(diff))
        descriptions.append(dict(fold=fold, held_out=sorted(set(scenes[test].tolist())),
                                 coefficients=dict(zip(features, models["logistic"].coef_[0].tolist())),
                                 tree=export_text(models["tree"], feature_names=list(features), show_weights=True)))
    assert (folds >= 0).all()
    for i, d in enumerate(decisions):
        for name, values in out.items():
            d[name] = tuple(values[2*i:2*i+2].tolist())
    return folds[::2].tolist(), descriptions
