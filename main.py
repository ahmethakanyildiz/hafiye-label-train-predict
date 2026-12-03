"""hafiye-label-train-predict: build, split, train, evaluate and export hafiye's false-positive model.

    python main.py build    --in dataset/findings_labeled.csv --out dataset/dataset.csv
    python main.py split    --in dataset/dataset.csv --out-dir dataset/split
    python main.py train    --in dataset/split/train.csv --out model.json --balance --refit-full
    python main.py evaluate --model model.json --in dataset/split/test.csv --common-passwords <hafiye>/defaultconfigs/configs/common-passwords.txt
    python main.py predict  --model model.json --value "candidate" [--identifier password --line '...' --path a/b.py]
    python main.py parity   --model model.json --out parity.json

Dataset CSV columns: value,label,identifier,path,line. The model input is the value features
followed by the context features (identifier, quoting, file type, test path, comparison).
"""

import argparse
import collections
import csv
import hashlib
import json
import os
import sys

import numpy as np

from core.context import CONTEXT_COLUMNS, compute_context, recover_identifier
from core.features import FEATURE_COLUMNS, compute_all, normalize_value
from core import model as mdl
from core.data import open_text, read_bytes

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

DATASET_COLUMNS = ["value", "label", "identifier", "path", "line"]


# ---------------------------------------------------------------- dataset

def read_rows(path):
    with open_text(path) as f:
        r = csv.DictReader(f)
        if r.fieldnames != DATASET_COLUMNS:
            raise SystemExit(f"{path}: header must be {','.join(DATASET_COLUMNS)} (build it with `main.py build`)")
        rows = list(r)
    for i, row in enumerate(rows, start=2):
        if row["label"] not in ("0", "1"):
            raise SystemExit(f"{path}:{i}: label must be 0 or 1, got {row['label']!r}")
    return rows


def features_of(row):
    return compute_all(row["value"], row["identifier"], row["line"], row["path"])


def load_dataset(path):
    """Returns (features, labels, values) for a dataset CSV."""
    rows = read_rows(path)
    X = np.asarray([features_of(r) for r in rows], dtype=np.float64)
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    return X, y, [r["value"] for r in rows]


def write_rows(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DATASET_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in DATASET_COLUMNS})


def _fmt(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.3f}"


# ---------------------------------------------------------------- build

def cmd_build(a):
    """findings_labeled.csv -> dataset.csv.

    Recovers the identifier of every finding, then deduplicates by (value, context features).
    A (value, context) pair is kept only if at least --min-agreement of its occurrences share
    one label."""
    with open_text(a.in_) as f:
        src = [r for r in csv.DictReader(f) if r["label"] in ("0", "1")]
    groups = collections.OrderedDict()
    no_ident = 0
    for r in src:
        # the identifier Hafiye extracted (as at scan time); older files only have the line
        ident = r.get("identifier") or recover_identifier(r["line"], r["value"])
        no_ident += ident == ""
        row = {"value": r["value"], "label": r["label"], "identifier": ident, "path": r["file"], "line": r["line"]}
        key = (r["value"], tuple(compute_context(r["value"], ident, r["line"], r["file"])))
        groups.setdefault(key, []).append(row)
    out, dropped = [], 0
    for rows in groups.values():
        votes = collections.Counter(r["label"] for r in rows)
        label, n = votes.most_common(1)[0]
        if n / len(rows) < a.min_agreement:
            dropped += 1
            continue
        rep = next(r for r in rows if r["label"] == label)
        out.append(rep)
    write_rows(a.out, out)
    pos = sum(r["label"] == "1" for r in out)
    print(f"labeled findings {len(src)} (identifier not recovered: {no_ident})")
    print(f"-> {a.out}: {len(out)} rows ({pos} secret, {len(out) - pos} not-secret), "
          f"{len({r['value'] for r in out})} unique values; contradictory groups dropped: {dropped}")


# ---------------------------------------------------------------- split

def cmd_split(a):
    """Stratified split grouped by value: a value never appears in both train and test."""
    from sklearn.model_selection import StratifiedGroupKFold

    rows = read_rows(a.in_)
    y = [r["label"] for r in rows]
    groups = [r["value"] for r in rows]
    k = max(2, round(1 / a.test_size))
    tr_idx, te_idx = next(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=a.seed).split(rows, y, groups))
    os.makedirs(a.out_dir, exist_ok=True)
    for name, idx in (("train.csv", tr_idx), ("test.csv", te_idx)):
        part = [rows[i] for i in idx]
        write_rows(os.path.join(a.out_dir, name), part)
        pos = sum(r["label"] == "1" for r in part)
        print(f"{name:10s} {len(part):6d} rows ({pos} secret, {len(part) - pos} not-secret)")


# ---------------------------------------------------------------- train

def cmd_train(a):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    X, y, values = load_dataset(a.in_)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    print(f"dataset: {len(y)} rows ({n_pos} secret, {n_neg} not-secret), {len(FEATURE_COLUMNS)} features")
    if n_pos < 2 or n_neg < 2:
        raise SystemExit("need at least 2 samples of each class")

    hidden = [int(h) for h in a.hidden.split(",") if h.strip()]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=a.test_size, random_state=a.seed).split(X, y, values))
    Xtr, Xte, ytr, yte = X[tr], X[te], y[tr], y[te]

    def fit(Xf, yf):
        prep = mdl.Preprocessor().fit(Xf)
        sw = None
        if a.balance:
            pos = yf.mean()
            sw = np.where(yf == 1, 0.5 / pos, 0.5 / (1 - pos))
        clf = mdl.train_mlp(prep.transform(Xf), yf, hidden, a.alpha, a.max_iter, a.seed, sw)
        return prep, clf

    prep, clf = fit(Xtr, ytr)
    p = mdl.predict_proba(mdl.to_model_dict(clf, prep), Xte)
    auc = roc_auc_score(yte, p)
    print(f"\nhold-out ({len(yte)} rows, unseen values): ROC-AUC={auc:.4f}  epochs={clf.n_iter_}")
    print("  thr   precision  recall    f1     kept_fp  dropped_secrets")
    for t in sorted({round(t, 2) for t in np.arange(0.1, 0.91, 0.1)} | {a.threshold}):
        pred = p >= t
        tp = int((pred & (yte == 1)).sum()); fp = int((pred & (yte == 0)).sum()); fn = int((~pred & (yte == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        mark = "  <- --threshold" if abs(t - a.threshold) < 1e-9 else ""
        print(f"  {t:.2f}  {prec:9.4f}  {rec:6.4f}  {f1:6.4f}  {fp:7d}  {fn:15d}{mark}")

    if a.refit_full:
        print("\nrefitting on the full dataset for export...")
        prep, clf = fit(X, y)

    data_hash = hashlib.sha256(read_bytes(a.in_)).hexdigest()[:16]
    m = mdl.to_model_dict(clf, prep, metadata={
        "trained_rows": int(len(y) if a.refit_full else len(ytr)),
        "training_data": os.path.basename(a.in_),
        "training_data_sha256_16": data_hash,
        "hidden": hidden,
        "alpha": a.alpha,
        "balanced": bool(a.balance),
        "seed": a.seed,
        "holdout_rows": int(len(yte)),
        "holdout_roc_auc": round(float(auc), 6),
    })
    mdl.save_model(m, a.out)
    print(f"\nmodel written to {a.out}")


# ---------------------------------------------------------------- evaluate

def cmd_evaluate(a):
    from sklearn.metrics import roc_auc_score

    m = mdl.load_model(a.model)
    rows = read_rows(a.in_)
    values = [r["value"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    p = mdl.predict_proba(m, [features_of(r) for r in rows])

    cps = set()
    if a.common_passwords:
        with open(a.common_passwords, encoding="utf-8", errors="ignore") as f:
            cps = {ln.strip() for ln in f if ln.strip()}
    in_cps = np.array([v in cps for v in values])

    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    print(f"{a.in_}: {len(y)} rows ({n_pos} secret, {n_neg} not-secret)")
    if 0 < n_pos < len(y):
        print(f"ROC-AUC (model only) = {roc_auc_score(y, p):.4f}")
    note = " + common-passwords (as hafiye)" if cps else ""
    print(f"decision: score >= thr{note}")
    print("  thr   precision  recall    f1     kept_fp  dropped_secrets  fp_reduction")
    for t in a.thresholds:
        keep = (p >= t) | in_cps
        tp = int((keep & (y == 1)).sum()); fp = int((keep & (y == 0)).sum()); fn = int((~keep & (y == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        red = 1 - fp / n_neg if n_neg else 0.0
        print(f"  {t:.2f}  {prec:9.4f}  {rec:6.4f}  {f1:6.4f}  {fp:7d}  {fn:15d}  {red:11.1%}")
    if a.show_errors:
        t = a.thresholds[len(a.thresholds) // 2]
        keep = (p >= t) | in_cps
        print(f"\nerrors at thr={t:.2f}:")
        for r, l, k, s in zip(rows, y, keep, p):
            if k != bool(l):
                print(f"  {'missed secret' if l else 'kept FP':13s} {s:.2f}  {r['value'][:50]!r:54} | {r['line'][:70]}")


# ---------------------------------------------------------------- predict

def cmd_predict(a):
    m = mdl.load_model(a.model)
    feats = compute_all(a.value, a.identifier, a.line, a.path)
    prob = float(mdl.predict_proba(m, [feats])[0])
    print(f"value={normalize_value(a.value)!r} identifier={a.identifier!r} path={a.path!r}")
    print(f"probability_secret={prob:.6f}")
    print(f"prediction={'SECRET' if prob >= a.threshold else 'NOT_SECRET'} (threshold={a.threshold})")
    if a.verbose:
        for c, v in zip(FEATURE_COLUMNS, feats):
            print(f"  {c}={_fmt(v)}")


# ---------------------------------------------------------------- parity

# Values that exercise every value feature, including unicode / whitespace quirks.
PARITY_VALUES = [
    "", "a", '""', "' padded '", '  "quoted"  ', " nbsp ", "\x1cfs\x1c",
    "hunter2", "P@ssw0rd!", "correcthorsebatterystaple", "AKIAIOSFODNN7EXAMPLE",
    "ghp_" + "16C7e42F292c6912E7710c838347Ae178B4a", "sk-proj-abc123DEF456ghi789",  # split so GitHub push protection does not flag it
    "edge.toString();", "config.get('db').password", "os.Getenv(\"DB_PASS\")",
    "a + b", "\"foo\" + bar", "x ?? y || z && w", "a->b => c << d >> e",
    "user_name_value", "my-secret-key-123", "a..b...c", "--x--y", "__init__",
    "getUserPasswordFromVault", "camelCaseString", "XMLHttpRequest", "arr[0]", "{key}",
    "fn (x)", "obj.method\t(", "list,", "map[string]int{", "aaaaaaaabbbb",
    "şifre123", "İstanbul", "ÀÉÎõü", "密码password", "pässwörd", "Ω≈ç√∫",
    "$2a$10$N9qo8uLOickgx2ZMRZoMyeIjZAgcfl7p92ldGxad68LJZdL17lhWy",
    "-----BEGIN RSA PRIVATE KEY-----", "the and ing ion", "1234567890",
    "${DB_PASSWORD}", "<%= password %>", "null", "None", "TODO",
]

# (value, identifier, line, path) cases that exercise every context feature.
PARITY_CONTEXTS = [
    ("old-password", "password", '    password="old-password",', "saleor/tests/test_user.py"),
    ("agg-key", "key", '        key="agg-key",', "saleor/app/tests/test_problems.py"),
    ("s3cr3t", "SECRET_KEY", "SECRET_KEY: s3cr3t", "proj/.github/workflows/ci.yml"),
    ("FeHkE_Qbu", "access_token", '"access_token": "FeHkE_Qbu",', "proj/api/client.ts"),
    ("tok3n", "authToken", "authToken = 'tok3n'", "proj/src/Auth.java"),
    ("hunter2", "dbPassword", "dbPassword: hunter2", "proj/.env.production"),
    ("x", "pwd", "if (pwd == x) {", "proj/lib/check.go"),
    ("abc", "passphrase", "passphrase != `abc`", "proj/docs/README.md"),
    ("v", "Authorization", "Authorization: v", "proj/Dockerfile"),
    ("v", "", "no identifier here v", "proj/notes.txt"),
    ("İ", "Key", "Key = İ", "Proj/Examples/sample.PY"),
    ("val", "sgp", "sgp=val", "a\\b\\fixtures\\x.yaml"),
    ("repeat", "token", "token = repeat; token = 'repeat'", "x/mocks/y.rb"),
    ("q", "secret", "secret = q", ""),
    # v4 features: locale and vendor paths, dotfiles, hex/base64 tokens, templates
    ("Wachtwoord", "password", "password=Wachtwoord", "src/main/resources/i18n/messages_nl.properties"),
    ("Mot de passe", "password", '"password": "Mot de passe"', "web/locales/fr/common.json"),
    ("comment", "token", 'token: "comment"', "webgoat/static/js/libs/mode-java.js"),
    ("value", "key", 'key: "value"', "node_modules/x/dist/app.min.js"),
    ("nAH2VzKrMrRjySLlt8HCdFU3tM2TUuUZgh39NX", "aws_secret_access_key", "aws_secret_access_key = nAH2VzKrMrRjySLlt8HCdFU3tM2TUuUZgh39NX", "cloud/.s3cfg"),
    ("51e61afee2c2667123fc9ed160a0a20b330c8f74", "HOMEBREW_GITHUB_API_TOKEN", "export HOMEBREW_GITHUB_API_TOKEN='51e61afee2c2667123fc9ed160a0a20b330c8f74'", ".bash_profile"),
    ("YWRtaW46YWRtaW4=", "auth", "_auth = YWRtaW46YWRtaW4=", ".npmrc"),
    ("*{password}", "password", 'th:value="*{password}"', "templates/registration.html"),
    ("{password}", "password", "value={password}", "src/AuthScreen.js"),
    ("</td><td><input", "Password", "<td>Password :</td><td><input", "webapp/login.jsp"),
    ('{"sub":"warren_boyd"}', "token", "token: '{\"sub\":\"warren_boyd\"}',", "src/auth/AuthScreen.spec.js"),
    ("ÿabcdef0123456789ABCDEF", "secret", "secret = 'ÿabcdef0123456789ABCDEF'", "x/hub"),
]


def cmd_parity(a):
    m = mdl.load_model(a.model)
    cases = [(v, "password", f'password = "{v}"', "proj/src/app.py") for v in PARITY_VALUES] + list(PARITY_CONTEXTS)
    feats = [compute_all(*c) for c in cases]
    probs = mdl.predict_proba(m, feats)
    out = {
        "model": m,
        "cases": [{"value": c[0], "identifier": c[1], "line": c[2], "path": c[3], "features": f, "probability": float(p)}
                  for c, f, p in zip(cases, feats, probs)],
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(cases)} parity cases written to {a.out}")


# ---------------------------------------------------------------- cli

def main():
    ap = argparse.ArgumentParser(prog="hafiye-label-train-predict", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="build the training table from labeled findings")
    p.add_argument("--in", dest="in_", required=True, help="findings_labeled.csv (output of label_findings.py)")
    p.add_argument("--out", default="dataset/dataset.csv")
    p.add_argument("--min-agreement", type=float, default=0.8)
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("split", help="stratified train/test split, grouped by value")
    p.add_argument("--in", dest="in_", required=True)
    p.add_argument("--out-dir", default="dataset/split")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("train", help="train the MLP and export model.json")
    p.add_argument("--in", dest="in_", required=True)
    p.add_argument("--out", default="model.json")
    p.add_argument("--hidden", default="32,16", help="hidden layer sizes, comma separated (default 32,16)")
    p.add_argument("--alpha", type=float, default=1e-4, help="L2 regularization (default 1e-4)")
    p.add_argument("--max-iter", type=int, default=2000)
    p.add_argument("--test-size", type=float, default=0.2, help="hold-out fraction for the training report")
    p.add_argument("--threshold", type=float, default=0.4, help="threshold highlighted in the report")
    p.add_argument("--balance", action="store_true", help="weight classes equally")
    p.add_argument("--refit-full", action="store_true", help="after the report, retrain on all rows before export")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("evaluate", help="evaluate a model on a dataset CSV")
    p.add_argument("--model", required=True)
    p.add_argument("--in", dest="in_", required=True)
    p.add_argument("--common-passwords", help="hafiye's common-passwords.txt, to mimic hafiye's keep rule")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6])
    p.add_argument("--show-errors", action="store_true", help="list misclassified rows at the middle threshold")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("predict", help="score a single value")
    p.add_argument("--model", required=True)
    p.add_argument("--value", required=True)
    p.add_argument("--identifier", default="", help="identifier the value is assigned to (e.g. password)")
    p.add_argument("--line", default="", help="full source line")
    p.add_argument("--path", default="", help="file path of the finding")
    p.add_argument("--threshold", type=float, default=0.4)
    p.add_argument("-v", "--verbose", action="store_true", help="print features")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("parity", help="write a golden file for hafiye's Go parity test")
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="parity.json")
    p.set_defaults(func=cmd_parity)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
