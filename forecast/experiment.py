"""Chronological model comparison. Selection receives no test observations."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .prepare import GROUPS, KEY, TARGET, split, validate


def metrics(y, p, t):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = p >= t
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    both = len(set(y)) == 2
    return {
        "n": len(y),
        "prevalence": float(y.mean()),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tp + tn) / len(y),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "mcc": float(matthews_corrcoef(y, pred)) if both else None,
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2 if both else None,
        "ap": float(average_precision_score(y, p)) if both else None,
        "auc": float(roc_auc_score(y, p)) if both else None,
        "brier": float(brier_score_loss(y, p)),
    }


def threshold(y, p):
    grid = np.unique(np.r_[np.linspace(0.02, 0.98, 193), p])
    positive = np.asarray(y, dtype=bool)
    pred = p[None, :] >= grid[:, None]
    tp = pred[:, positive].sum(axis=1).astype(float)
    fp = pred[:, ~positive].sum(axis=1).astype(float)
    fn = positive.sum() - tp
    tn = (~positive).sum() - fp
    f1 = 2 * tp / (2 * tp + fp + fn)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, denom, out=np.zeros_like(tp), where=denom > 0)
    precision = tp / np.maximum(tp + fp, 1)
    return float(grid[np.lexsort((grid, precision, mcc, f1))[-1]])


def fit(train, val, cfg):
    candidates = {}
    for group, cols in GROUPS.items():
        models = {
            "logistic": make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    C=2,
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=cfg["seed"],
                ),
            ),
            "forest": RandomForestClassifier(
                n_estimators=cfg["trees"],
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=cfg["seed"],
                n_jobs=1,
            ),
        }
        for family, m in models.items():
            m.fit(train[cols], train[TARGET])
            candidates[group + "_" + family] = lambda frame, m=m, cols=cols: (
                m.predict_proba(frame[cols])[:, 1]
            )

    def score(fn):
        p = fn(val)
        t = threshold(val[TARGET], p)
        return {"threshold": t, **metrics(val[TARGET], p, t)}

    scores = {k: score(fn) for k, fn in candidates.items()}

    def rank(k):
        return tuple(scores[k][m] for m in ("ap", "f1", "mcc"))

    members = [
        max((k for k in candidates if k.endswith(f)), key=rank)
        for f in ("logistic", "forest")
    ]
    candidates["vote"] = lambda frame: np.mean(
        [candidates[k](frame) for k in members], axis=0
    )
    scores["vote"] = score(candidates["vote"])
    return candidates, scores, max(scores, key=rank), members


def run(frame, cfg):
    w = validate(frame)
    train, val, test = split(w, cfg)
    candidates, scores, winner, members = fit(train, val, cfg)
    history = train[TARGET].mean()
    candidates["always_positive"] = lambda x: np.ones(len(x))
    candidates["train_prior"] = lambda x: np.full(len(x), history)
    results = {}
    predictions = test[[KEY, TARGET]].copy()
    for k, fn in candidates.items():
        p = fn(test)
        t = scores.get(k, {}).get("threshold", 0.5)
        predictions[k] = p
        results[k] = {"threshold": t, **metrics(test[TARGET], p, t)}
    return {
        "splits": [len(train), len(val), len(test)],
        "selected": winner,
        "vote_members": members,
        "validation": scores,
        "test": results,
    }, predictions
