"""Rule-based labeling of hafiye *assign* findings from real repositories.

Input: SARIF files produced with `hafiye -d <repo> -dv -dm -o <repo>.sarif`
(false-positive elimination off, masking off). For every assign finding the
source line is re-read and labeled from its CONTEXT, following CredData's
ground rules (github.com/Samsung/CredData):

  * a string literal assigned to a credential identifier is a secret (1),
    also in tests and examples;
  * function calls, variable/env references, expressions, obvious
    placeholders, localization strings and markup are not (0);
  * file type matters: in languages that need quotes for strings
    (.py/.js/.java/...), an unquoted value is code, not a credential;
    in config formats (.yml/.properties/.env/...) unquoted values count.

The model only ever sees the extracted VALUE; the rules use the line, the
file type, the identifier and the path, so labels are not a function of the
model's own features. Findings no rule can decide get label "review".

    python label_findings.py --sarif-dir <dir with .sarif files> --root <dir with the scanned repos> \
        --overrides dataset/manual_overrides.csv --out dataset/findings_labeled.csv
"""

import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

from core.context import recover_identifier
from core.data import exists as data_exists, open_text


CODE_EXT = {".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".java", ".kt", ".kts", ".scala", ".groovy", ".cs",
            ".go", ".rb", ".php", ".swift", ".m", ".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".dart", ".vue", ".svelte",
            ".lua", ".pl", ".r", ".ex", ".exs", ".erl", ".clj", ".fs", ".vb"}
CONFIG_EXT = {".yml", ".yaml", ".properties", ".env", ".ini", ".cfg", ".conf", ".toml", ".sh", ".bash", ".zsh",
              ".bat", ".cmd", ".ps1", ".tf", ".tfvars", ".hcl", ".dockerfile", ".service", ".j2", ".tpl", ".erb",
              ".gradle", ".sbt", ".cnf", ".config", ".xml", ".plist", ".gitconfig", ".npmrc", ".pypirc", ".netrc",
              ".dockercfg", ".htpasswd", ".pgpass", ".json"}
DOC_EXT = {".md", ".rst", ".adoc", ".txt", ".html", ".htm", ".tex", ".ipynb", ".org", ".csv", ".log"}

I18N_PATH = re.compile(r"(?i)(?:^|/)(?:locales?|i18n|l10n|lang|langs|languages|translations?|nls)(?:/|$)|"
                       r"messages(?:_[a-z]{2}(?:_[A-Z]{2})?)?\.properties$|\.po$|\.pot$|\.xlf$|\.resx$|"
                       r"(?:^|/)[a-z]{2}(?:[-_][A-Za-z]{2})?\.(?:json|ya?ml|js|ts)$")

PLACEHOLDER_RE = re.compile(r"(?i)^(?:<[^<>]*>|\$\{[^}]*\}?|\$\{\{.*|\{\{.*\}\}|\{[A-Za-z_][\w.]*\}|%\(?[\w.]*\)?s|"
                            r"\$[A-Za-z_][\w]*|%[A-Za-z_]+%|@[A-Za-z_]+@|#\{.*\}|<%=?.*%>|\$\(.*\)|"
                            r"x{3,}|\*{3,}|\.{3,}|-{3,}|_{3,}|#{3,}|.*(?:x{6,}|X{6,}|\*{4,}|0{8,}).*|.*\{\{.*|"
                            r".*\b(?:your|my)[_\- ]?(?:own[_\- ]?)?(?:password|passwd|pass|pwd|token|secret|key|api[_\- ]?key)\b.*|"
                            r"(?:.*[_\- ])?your[_\- ].*|.*\.\.\.+.*|.*\bnot[_\- ]?a[_\- ]?real\b.*|(?:mock|fake)[_\-].*|.*[_\-](?:mock|fake)|"
                            r".*(?:replace|change)[_\- ]?(?:me|this|it)\b.*|.*\b(?:placeholder|redacted|example|sample|dummy|"
                            r"insert|enter[_\- ]?your|put[_\- ]?your|todo|tbd|fixme|fill[_\- ]?in)\b.*|"
                            r"(?:none|null|nil|undefined|true|false|empty|n/?a|-|''|\"\"))$")
KEYWORDS = {"string", "str", "object", "function", "number", "boolean", "bool", "int", "integer", "text", "char",
            "byte", "bytes", "any", "void", "array", "list", "dict", "map", "hash", "new", "var", "let", "const",
            "return", "this", "self", "super", "type", "value", "values", "key", "keys", "password", "passwd",
            "secret", "token", "auth", "pwd", "passphrase", "authorization", "required", "optional", "hidden",
            "password:", "basic", "bearer", "digest", "token:", "negotiate", "ntlm", "jwt", "oauth", "oauth2",
            "apikey", "api_key", "template", "example", "sample", "sha1", "sha256", "sha512", "md5", "hmac", "aes", "rsa", "ecdsa", "ed25519"}
TOKEN_FORMAT_RE = re.compile(r"(?:AKIA|ASIA)[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{36,}|github_pat_\w{40,}|glpat-[\w-]{20}|"
                             r"xox[abpors]-[\w-]{10,}|[rs]k_(?:live|test)_[A-Za-z0-9]{16,}|AIza[\w-]{35}|"
                             r"eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]*|SG\.[\w-]{22}\.[\w-]{43}|npm_[A-Za-z0-9]{36}|"
                             r"-----BEGIN[ A-Z]*PRIVATE KEY|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z]{30,}|"
                             r"dop_v1_[a-f0-9]{64}|shp(?:at|ss|ca|pa)_[a-fA-F0-9]{32}")
CODEISH_RE = re.compile(r"[()\[\]{};]|=>|->|::|\+\s|\s\+|&&|\|\||\?\.|\bnew\b|^\.|\.$")
# Token type names used by syntax highlighters / grammars (ace, CodeMirror, Monaco, Prism, highlight.js,
# TextMate): `token: "keyword.operator"` is a scope name, not a credential.
HIGHLIGHT_VOCAB = set("""
comment doc tag keyword operator identifier string text constant numeric language boolean escape delimiter
reference paren lparen rparen bracket brace punctuation support function dom storage type variable parameter
entity other attribute name value meta invalid illegal empty line empty_line regexp charclass quasi start end
markup heading list bold italic underline strikethrough quote raw code xml html css js json yaml php sql
whitespace tag-whitespace tag-close tag-open attribute-name attribute-equals attribute-value lang class
builtin special instance definition declaration modifier annotation decorator character control flow
property selector unit color label symbol namespace interface struct enum macro preprocessor directive
doctype cdata pi dtd source block inline separator accessor arithmetic assignment logical comparison
quoted single double triple heredoc interpolated template embedded unquoted documentation line-comment
block-comment section emphasis strong link url image table row cell
""".split())
HIGHLIGHT_PATH_RE = re.compile(r"(?i)(?:^|/)(?:mode-[\w-]+\.js|ace(?:[-./]|$)|prism[\w.-]*|codemirror[\w./-]*|"
                               r"highlight(?:\.js|js)?[\w./-]*|monaco[\w./-]*|[\w-]*\.tmlanguage(?:\.json)?|"
                               r"[\w-]*(?:lexer|grammar|syntax|highlighter|tokenizer)[\w-]*\.(?:js|ts|json|ya?ml))$")


# '" + encoded_password + "', '` + resMatch + `', '" . $pass_new . "': the value is the expression
# between two string pieces, not a literal
CONCAT_FRAGMENT_RE = re.compile(r"""^\s*["'`]\s*(?:\+|\.(?!\w)|\$\{)|(?:\+|(?<!\w)\.)\s*["'`]\s*$""")


FINGERPRINT_LINE_RE = re.compile(r"^[0-9a-f]{40}:[^:]+:[\w\-]+:\d+$")
VERSION_RE = re.compile(r"[\(\[]?[~^>=<v]*\d+(?:\.\d+)+[\w.\-+]*(?:\s*,\s*[\d.]*)?[\)\]]?"
                        r"|[\(\[],?\s*\d+(?:\.\d+)*\s*,?\s*(?:\d+(?:\.\d+)*)?[\)\]]")


def is_name_constant(identifier, value):
    """Port of Hafiye's util.IsNameConstant: value is only its own multi-word name."""
    identifier = re.split(r"[.>:]", identifier)[-1]
    words = [w for w in re.split(r"[_\-. ]+", value) if w]
    if len(words) < 2 or not all(w.isalpha() and w.isascii() for w in words):
        return False
    letters = lambda t: re.sub(r"[^a-z]", "", t.lower())
    return letters(value) != "" and letters(value) == letters(identifier)


def is_highlight_token(ident, vs, path):
    if ident != "token":
        return False
    if HIGHLIGHT_PATH_RE.search(path.replace("\\", "/")):
        return True
    parts = [x for x in re.split(r"[.\s]+", vs.lower()) if x]
    return bool(parts) and all(x in HIGHLIGHT_VOCAB or all(y in HIGHLIGHT_VOCAB for y in x.split("-")) for x in parts)


CRED_WORDS_RE = re.compile(r"(?i)\b(?:password|passwd|token|key|secret|credentials?|access|api|auth\w*|account|login|"
                           r"user(?:name)?|id|uri|url|endpoint|method|service|connection|webhook|integration|client|"
                           r"master|personal|private|registry|bearer|tenant)\b")
WORDS_RE = re.compile(r"^[A-Za-z][a-z]+(?:[ _.\-][A-Za-z][a-z]+)+[.!?:]?$")
RANDOMISH_RE = re.compile(r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)[A-Za-z0-9+/=_\-]{16,}$|^[a-fA-F0-9]{24,}$")


def ext_of(path):
    base = os.path.basename(path).lower()
    if base in ("dockerfile", "makefile", "jenkinsfile", "procfile", "vagrantfile"):
        return ".dockerfile"
    if base.startswith(".env"):
        return ".env"
    if base in (".npmrc", ".pypirc", ".netrc", ".dockercfg", ".gitconfig", ".pgpass", ".htpasswd"):
        return "." + base.lstrip(".")
    return os.path.splitext(base)[1]


IDENT_OP_RE = re.compile(r"(?i)(?:^|[^A-Za-z0-9_\-])[\"']?(password|passwd|passphrase|secret|key|token|authorization|auth|pwd|sourcegraph|sgp)[\"']?\s*(?::|===|==|=)\s*")

IDENT_OP_LOOSE_RE = re.compile(r"(?i)[\"']?([A-Za-z0-9_\-.]*?)(password|passwd|passphrase|secret|key|token|authorization|auth|pwd|sourcegraph|sgp)[\"']?\s*(?::|===|==|=)\s*")
CRED_KEY_PREFIX_RE = re.compile(r"(?i)(?:api|secret|private|access|auth|client|encryption|signing|master|license)[_\-.]?$")


def locate(line, value):
    """Find the identifier/operator occurrence the value was extracted from.
    Returns (identifier, quoted, rest_after_value)."""
    probe = value[: max(1, min(len(value), 12))]
    for m in IDENT_OP_RE.finditer(line):
        rest = line[m.end():]
        quoted = bool(rest) and rest[0] in "\"'`"
        body = rest[1:] if quoted else rest
        if body.startswith(probe):
            return m.group(1).lower(), quoted, body[len(value):]
    # Prefixed identifiers (hafiye -ep): auth_token, accessToken, api_key, ...
    for m in IDENT_OP_LOOSE_RE.finditer(line):
        rest = line[m.end():]
        quoted = bool(rest) and rest[0] in "\"'`"
        body = rest[1:] if quoted else rest
        if body.startswith(probe):
            ident = m.group(2).lower()
            if ident == "key" and CRED_KEY_PREFIX_RE.search(m.group(1)):
                ident = "secret"
            return ident, quoted, body[len(value):]
    return "", False, ""


def label(value, line, path, identifier=""):
    """Returns (label, reason): label is 1, 0 or 'review'. identifier is the name Hafiye
    extracted (SARIF properties.identifier); it is recovered from the line if empty."""
    ident, quoted, after = locate(line, value)
    v = value.strip()
    vs = v.strip("\"'`")
    low = vs.lower()
    ext = ext_of(path)
    rel = path.replace("\\", "/")
    comparison = bool(re.search(r"(?:===?|!==?)\s*[\"'`]?" + re.escape(value[:20]), line))

    if "\ufffd" in line or re.search(r"[\x00-\x08\x0e-\x1f]", line + value):
        return "skip", "binary-content"
    if TOKEN_FORMAT_RE.search(vs) and not PLACEHOLDER_RE.match(vs.rstrip(",;)`\"'")):
        return 1, "known-token-format"
    if len(line) > 400 or re.search(r"\.min\.(?:js|css)$|[-.]bundle\.js$", path):
        return (0, "minified-code") if CODEISH_RE.search(vs) or not quoted else ("skip", "minified-line")
    if not vs or len(vs) == 1:
        return 0, "empty-or-1char"
    if CONCAT_FRAGMENT_RE.search(v):
        return 0, "concatenation-fragment"
    if FINGERPRINT_LINE_RE.match(line.strip()):
        return 0, "scanner-fingerprint"   # <commit>:<path>:<rule>:<line> (gitleaks ignore files)
    if VERSION_RE.fullmatch(vs.rstrip(",;")):
        return 0, "version-or-number"     # "jsonwebtoken": "^9.0.2", "(,10.0.32767]", 1234.5678
    if I18N_PATH.search(rel):
        return 0, "i18n-file"
    if is_highlight_token(ident, vs.rstrip(",;"), rel):
        return 0, "syntax-token-type"
    if low in KEYWORDS or low.rstrip(",;:)") in KEYWORDS:
        return 0, "keyword/type/scheme"
    if PLACEHOLDER_RE.match(vs.rstrip(",;")):
        return 0, "placeholder/env-ref"
    if re.fullmatch(r"</?[A-Za-z][^>]*>.*|.*</[A-Za-z]+>.*", vs):
        return 0, "markup"

    if is_name_constant(identifier or recover_identifier(line, value) or ident or "", vs):
        return 0, "name-constant"       # ACCESS_TOKEN = "access_token": Hafiye drops these before the model
    if "/.github/" in "/" + path.replace("\\", "/") and low in ("write", "read", "none"):
        return 0, "workflow-permission"  # id-token: write
    if ident and re.search(r"(?i)(?:[:@\[]|v-bind:)" + ident + r"\]?\s*=\s*[\"']", line):
        return 0, "template-binding"

    is_code = ext in CODE_EXT
    is_config = ext in CONFIG_EXT or ext == ""
    is_doc = ext in DOC_EXT

    if is_code and not quoted:
        return 0, "unquoted-in-code"
    if CODEISH_RE.search(vs) and not quoted:
        return 0, "code-expression"
    if not quoted and re.fullmatch(r"[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)+[,;)]*", vs):
        return 0, "member-reference"

    # identifier "key" is mostly lookup/map/React keys: only random-looking values are secrets
    if ident == "key":
        if RANDOMISH_RE.match(vs) and len(vs) >= 16 and sum(ch.isdigit() for ch in vs) >= 2:
            return 1, "key-randomish-literal"
        return 0, "key-lookup-name"

    if not quoted and vs.isalpha() and re.match(r"\s+[A-Za-z]{2,}", after) and not is_code:
        return 0, "unquoted-sentence-word"
    if quoted or is_config:
        if comparison and not quoted:
            return 0, "comparison-operand"
        if " " in vs and not re.search(r"\d", vs) and (CRED_WORDS_RE.search(vs) or "(" in vs):
            return 0, "descriptive-label"
        if WORDS_RE.match(vs) and " " in vs and len(vs.split()) >= 3 and not re.search(r"\d", vs):
            return "review", "sentence-like-literal"
        if re.fullmatch(r"[a-z]+(?:\.[a-z][a-z0-9_-]*)+", vs):
            return "review", "dotted-lowercase"
        return 1, "credential-literal" + ("-doc" if is_doc else "" if quoted else "-config")

    if is_doc:
        if re.fullmatch(r"[\W_]+", vs):
            return 0, "punctuation"
        return "skip", "doc-unquoted"
    return "review", "unclassified"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sarif-dir", required=True)
    ap.add_argument("--root", action="append", required=True, help="directories that contain the scanned repos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides", help="CSV with repo,file,line_no,value,label: manual labels that win over rules")
    a = ap.parse_args()

    overrides = {}
    if a.overrides and data_exists(a.overrides):
        with open_text(a.overrides) as f:
            for o in csv.DictReader(f):
                overrides[(o["repo"], o["file"], int(o["line_no"]), o["value"])] = int(o["label"])
    rows = []
    skipped = Counter()
    for sp in sorted(glob.glob(os.path.join(a.sarif_dir, "*.sarif"))):
        repo = os.path.splitext(os.path.basename(sp))[0]
        with open(sp, encoding="utf-8") as f:
            results = json.load(f)["runs"][0]["results"]
        cache = {}
        for r in results:
            if (r.get("properties") or {}).get("hafiyeRule") != "assign":
                continue
            loc = r["locations"][0]["physicalLocation"]
            uri, ln, value = loc["artifactLocation"]["uri"], loc["region"]["startLine"], loc["region"]["snippet"]["text"]
            line = ""
            for root in a.root:
                p = os.path.join(root, uri)
                if p not in cache and os.path.isfile(p):
                    try:
                        with open(p, encoding="utf-8", errors="replace") as fh:
                            cache[p] = fh.read().splitlines()
                    except OSError:
                        cache[p] = []
                if p in cache:
                    lines = cache[p]
                    line = lines[ln - 1] if 0 < ln <= len(lines) else ""
                    break
            identifier = (r.get("properties") or {}).get("identifier", "")
            lab, why = label(value, line, uri, identifier)
            key = (repo, uri, ln, value)
            if key in overrides:
                lab, why = overrides[key], "manual-review"
            if lab == "skip":
                skipped[why] += 1
                continue
            rows.append({"repo": repo, "file": uri, "line_no": ln, "value": value, "identifier": identifier,
                         "label": lab, "reason": why, "line": line.strip()[:300]})

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["repo", "file", "line_no", "value", "identifier", "label", "reason", "line"])
        w.writeheader()
        w.writerows(rows)

    c = Counter(str(r["label"]) for r in rows)
    print(f"{len(rows)} findings from {len(glob.glob(os.path.join(a.sarif_dir, '*.sarif')))} scans: {dict(c)}")
    if skipped:
        print(f"skipped (not written): {dict(skipped)}")
    for reason, n in Counter(r["reason"] for r in rows).most_common():
        print(f"  {n:6d}  {reason}")
    per_repo = defaultdict(int)
    for r in rows:
        per_repo[r["repo"]] += 1
    print("per repo:", dict(sorted(per_repo.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
