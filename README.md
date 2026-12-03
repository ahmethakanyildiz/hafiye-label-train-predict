# hafiye-label-train-predict

Labeling, training and testing of the neural network that [Hafiye](https://github.com/ahmethakanyildiz/hafiye) uses to eliminate false positives from its *assign* findings. The network is trained here in Python, and Hafiye runs it in pure Go.

The model input is 36 features of a finding:
- **20 value features** (`core/features.py`)
- **16 context features** (`core/context.py`):
  - identifier class (password, secret, token, key, compound name)
  - whether the value is quoted
  - file type (code, config, documentation)
  - whether the path is a test or fixture
  - whether the line is a comparison

Both files are ports of Hafiye's Go code, and the parity test keeps them identical.

## Data

| Stage | File | Contents |
|---|---|---|
| Labeled findings | `dataset/findings_labeled.csv` | 50,548 assign findings from 57 public repositories, with the identifier Hafiye extracted, the source line and the labeling reason |
| Training table | `dataset/dataset.csv` | 26,084 rows (`value,label,identifier,path,line`), deduplicated by (value, context): 4,621 secret / 21,463 not-secret |
| Split | `dataset/split/train.csv`, `test.csv` | 20,867 / 5,217 rows, stratified by label and grouped by value |
| Sources | `dataset/sources.csv` | URL, commit and license of every scanned repository |
| Manual labels | `dataset/manual_overrides.csv` | 684 hand-made labels that take precedence over the rules (611 of them match findings of the current scan) |

Except for `sources.csv`, these files are shipped inside `dataset/dataset.zip`, because the labeled values come from public repositories and include many real-looking credentials. The scripts read a path such as `dataset/split/train.csv` from disk if it exists and otherwise from the archive, so no extraction is needed; to look at the files, run `python -m zipfile -e dataset/dataset.zip dataset/`. Extracted and rebuilt CSVs are ignored by git.

| Repository group | Examples | Why it is included |
|---|---|---|
| Deliberately vulnerable apps and "goat" projects | OWASP WebGoat, Juice Shop, NodeGoat, RailsGoat, crAPI, Security Shepherd, iGoat, WrongSecrets, DVWA, VAmPI, TerraGoat, CloudGoat, Kubernetes Goat | Realistic hardcoded secrets |
| Test fixtures of secret scanners | CredSweeper, detect-secrets, gitleaks, trufflehog, ggshield, whispers, earlybird | Many secrets in every format |
| Popular general-purpose projects | Apache Airflow, Django, Keycloak, HashiCorp Vault, Nextcloud, Strapi, Mastodon, Bitwarden, Spring Security, Laravel, Ansible | Realistic false positives |

How the labels were made:

1. **Scan.** Every repository was shallow-cloned at a fixed commit and scanned with Hafiye itself, with false-positive elimination and masking off (`-dv -dm`). Every assign-kind finding is kept (assignments, function arguments, setters, space-separated settings, command-line options) with the identifier Hafiye extracted, so the training values and names have exactly the shape the scanner sees.
2. **Label.** `label_findings.py` labeled each finding from its context, following the ground rules of Samsung's [CredData](https://github.com/Samsung/CredData). The context is the source line, the file type, the identifier, whether the value is quoted, and the path (localization file, minified bundle, test, …).
   - A string literal assigned to a credential identifier is a **secret**, even in tests or examples.
   - Function calls, variable/env references, expressions, concatenation fragments (`" + encoded_password + "`), obvious placeholders, localization strings, markup, lookup keys, syntax-highlighter token names, package versions, scanner fingerprint lines and constants whose value is their own name are **not secrets**.
3. **Review.** Findings that no rule could decide were labeled by hand (`manual_overrides.csv`). Findings from binary files, minified lines and unquoted values in documentation were excluded.
4. **Build.** `main.py build` uses the identifier Hafiye extracted (recovering it from the line for older files) and deduplicates by (value, context features) with a majority vote. A group is kept only if at least 80% of it shares one label.

## Code

| Path | Description |
|---|---|
| `label_findings.py` | Labels Hafiye SARIF findings from their context, following CredData's rules |
| `main.py` | `build`, `split`, `train`, `evaluate`, `predict`, `parity` |
| `ablation.py` | Random Forest vs MLP with the 20 value features and with all 36 features, on the same split |
| `core/features.py`, `core/context.py` | Value and context features; ports of `scanner/util/fp.go` and `scanner/util/context.go` |
| `core/model.py` | Preprocessing, MLP training, JSON export and the reference forward pass |
| `core/data.py` | Reads the dataset CSVs from disk or from `dataset/dataset.zip` |
| `model.json` / `parity.json` | The trained model (format `hafiye-mlp-v2`), and the golden file for Hafiye's Go parity test |

## Results

On the test split (5,217 rows: 924 secrets, 4,293 false positives), with Hafiye's decision rule (score ≥ threshold, or in the common passwords list):

| Threshold | Secrets kept (recall) | False positives removed | Precision |
|---|---|---|---|
| 0.3 | 97.6% | 90.1% | 67.9% |
| **0.4 (default)** | **97.1%** | **91.1%** | **70.1%** |
| 0.5 | 96.4% | 91.9% | 71.9% |
| 0.6 | 93.9% | 92.9% | 73.9% |
| 0.7 | 92.3% | 93.6% | 75.6% |

ROC-AUC: **0.976** (PR-AUC 0.879). The test split holds the candidates of every assignment form with their real identifiers, so it is harder than a split of the original assignment form alone.

Retrained on the same split with the same features, a Random Forest reaches practically the same accuracy (36 features: ROC-AUC 0.981, PR-AUC 0.897; 20 value features: 0.929 / 0.704, against the MLP’s 0.937 / 0.734), so the gain comes from the data and the context features; the MLP is more than three orders of magnitude smaller (≈ 14 KB of weights against ≈ 69 MB). The comparison is reproduced by `ablation.py`.

Independent check of the whole scanner on two repositories that are in none of the training data (CSPF-Founder/JavaVulnerableLab, snyk/goof), against pooled ground truth: Hafiye 4 reaches precision 61.5%, recall 96.0%, F1 0.75, against Hafiye 1.3’s 0.53 (Gitleaks with assignment rules: 0.68; Gitleaks default: 0.14; TruffleHog default: 0.07). On five further repositories that were also used during development, the total F1 is 0.92 for Hafiye 4, 0.80 for Xygeni, 0.58 for Gitleaks with assignment rules and 0.57 for OpenText Fortify Agentic Analyzer.

## Usage

```
pip install -r requirements.txt

python main.py build    --in dataset/findings_labeled.csv --out dataset/dataset.csv
python main.py split    --in dataset/dataset.csv --out-dir dataset/split
python main.py train    --in dataset/split/train.csv --out model.json --balance --refit-full
python main.py evaluate --model model.json --in dataset/split/test.csv --common-passwords <hafiye>/defaultconfigs/configs/common-passwords.txt
python main.py predict  --model model.json --value "candidate" --identifier password --line 'password = "candidate"' --path app/settings.py
python main.py parity   --model model.json --out parity.json
```

- `build` recovers the identifier of each finding from its line, then deduplicates by (value, context features) with a majority vote.
- `split` keeps every value on one side, so test values are never seen in training.

To use a new model in Hafiye:
1. Copy `model.json` to `defaultconfigs/configs/model.json` and `parity.json` to `scanner/util/testdata/parity.json`.
2. Run `go test ./...`.

Any change to the features must be made in both languages: `core/features.py` ↔ `scanner/util/fp.go`, and `core/context.py` ↔ `scanner/util/context.go`.

## Rebuilding the dataset

The commands behind the steps above:

1. Scan each repository with Hafiye, with false-positive elimination and masking off:
   ```
   hafiye -d <repo> -dv -dm -o <repo>.sarif
   ```
2. Label the findings:
   ```
   python label_findings.py --sarif-dir <sarif dir> --root <repos dir> --overrides dataset/manual_overrides.csv --out dataset/findings_labeled.csv
   ```
3. Build the training table:
   ```
   python main.py build --in dataset/findings_labeled.csv --out dataset/dataset.csv
   ```

## Notes

- **Labels are weak supervision.** They come from rules plus a manual review, not from human verification. A spot audit of about 200 findings in an earlier labeling round estimated their accuracy at roughly 90–95%; random samples were reviewed again in the last round.
- **Optimistic test scores.** The labeling rules look at context, such as quoting and file type, that the model also sees. A model trained on the same split with only the 20 value features reaches a ROC-AUC of 0.937. The independent check above, on repositories that are in none of the training data, is the more reliable figure.
- **Known model weaknesses.** Word-like test passwords in test files (`password="old-password"`) are sometimes dropped, and dictionary words are left to the common passwords list.
- **Licensing.** The data comes from repositories under various licenses (see `sources.csv`), and `findings_labeled.csv` contains source lines. Some values may be real leaked credentials. Review the data before publishing it.
