"""Controlled ablation on the fixed train/test split: Random Forest vs MLP, 20 value features vs all 36.

Model-only scores (no common-passwords rule). Sizes: pickled Random Forest vs the MLP's raw weights.
usage: python ablation.py
"""
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import core.model as mdl
from core.features import FEATURE_COLUMNS, VALUE_COLUMNS
from main import load_dataset

Xtr, ytr, _ = load_dataset("dataset/split/train.csv")
Xte, yte, _ = load_dataset("dataset/split/test.csv")
n_val = len(VALUE_COLUMNS)


def report(name, nfeat, p, size):
    pred = p >= 0.4
    tp = int((pred & (yte == 1)).sum())
    fp = int((pred & (yte == 0)).sum())
    rec = tp / int(yte.sum())
    fp_removed = 1 - fp / int((yte == 0).sum())
    print(f"{name:14s} {nfeat:3d}  ROC-AUC {roc_auc_score(yte, p):.3f}  PR-AUC {average_precision_score(yte, p):.3f}"
          f"  recall@0.4 {rec:.1%}  FP-removed@0.4 {fp_removed:.1%}  size {size}")


for nfeat in (n_val, len(FEATURE_COLUMNS)):
    A, B = Xtr[:, :nfeat], Xte[:, :nfeat]
    rf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=42).fit(A, ytr)
    report("RandomForest", nfeat, rf.predict_proba(B)[:, 1], f"{len(pickle.dumps(rf)) / 1e6:.0f} MB")
    prep = mdl.Preprocessor()
    prep._mask = prep._mask[:nfeat]  # the first nfeat columns
    prep.fit(A)
    pos = ytr.mean()
    sw = np.where(ytr == 1, 0.5 / pos, 0.5 / (1 - pos))
    clf = mdl.train_mlp(prep.transform(A), ytr, [32, 16], 1e-4, 2000, 42, sw)
    p = clf.predict_proba(prep.transform(B))[:, 1]
    nweights = sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_)
    report("MLP", nfeat, p, f"{nweights * 8 / 1e3:.0f} KB ({nweights} params)")
