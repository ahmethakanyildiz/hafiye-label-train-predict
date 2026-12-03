"""Context features: where and how a value was assigned.

Mirrors hafiye's scanner/util/context.go exactly; the `parity` command checks it.
Inputs are the extracted value, the identifier it was assigned to, the full
source line and the finding's path.
"""

import re

CONTEXT_COLUMNS = [
    "id_password",
    "id_secret",
    "id_token",
    "id_key",
    "id_compound",
    "value_quoted",
    "file_code",
    "file_config",
    "file_doc",
    "path_test",
    "line_comparison",
    # v4
    "path_locale",
    "path_vendor",
    "value_hex_b64",
    "value_template",
    "value_has_space",
]

BASE_IDENTIFIERS = {"password", "passwd", "passphrase", "secret", "key", "token",
                    "authorization", "auth", "pwd", "sourcegraph", "sgp",
                    "pass", "pw", "credential", "credentials", "apikey", "salt"}

CODE_EXT = {".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".java", ".kt", ".kts", ".scala", ".groovy",
            ".cs", ".go", ".rb", ".php", ".swift", ".m", ".c", ".h", ".cc", ".cpp", ".hpp", ".rs", ".dart",
            ".vue", ".svelte", ".lua", ".pl", ".r", ".ex", ".exs", ".erl", ".clj", ".fs", ".vb"}
CONFIG_EXT = {".yml", ".yaml", ".properties", ".env", ".ini", ".cfg", ".conf", ".toml", ".sh", ".bash", ".zsh",
              ".bat", ".cmd", ".ps1", ".tf", ".tfvars", ".hcl", ".json", ".xml", ".plist", ".gradle", ".npmrc",
              ".pypirc", ".netrc", ".dockercfg", ".htpasswd", ".pgpass", ".config", ".cnf", ".j2", ".tpl",
              ".erb", ".service"}
CONFIG_NAMES = {"dockerfile", "makefile", "jenkinsfile", "procfile", "vagrantfile", "credentials", "hub"}
DOC_EXT = {".md", ".rst", ".adoc", ".txt", ".html", ".htm", ".tex", ".ipynb", ".org", ".csv", ".log"}

TEST_MARKERS = ["/test/", "/tests/", "/testing/", "/__tests__/", "/spec/", "/specs/", "/fixtures/", "/fixture/",
                "/testdata/", "/mocks/", "/mock/", "/examples/", "/example/", "/samples/", "/sample/", "/demo/",
                "/test_", "_test.", ".test.", ".spec.", "/conftest."]

QUOTES = "\"'`"


def _ascii_lower(s: str) -> str:
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in s)


def _alnum_lower(s: str) -> str:
    return "".join(c for c in _ascii_lower(s) if "a" <= c <= "z" or "0" <= c <= "9")


def _basename(path: str) -> str:
    p = path.replace("\\", "/")
    return p[p.rfind("/") + 1:]


def file_class(path: str) -> str:
    base = _ascii_lower(_basename(path))
    if base in CONFIG_NAMES or base.startswith(".env"):
        return "config"
    if len(base) > 1 and base[0] == "." and "." not in base[1:]:
        return "config"
    i = base.rfind(".")
    ext = base[i:] if i >= 0 else ""
    if ext in CODE_EXT:
        return "code"
    if ext in CONFIG_EXT:
        return "config"
    if ext in DOC_EXT:
        return "doc"
    return "other"


def is_test_path(path: str) -> bool:
    p = "/" + _ascii_lower(path.replace("\\", "/"))
    return any(m in p for m in TEST_MARKERS)


def value_quoted(value: str, identifier: str, line: str) -> bool:
    if not value:
        return False
    start = 0
    if identifier:
        pos = line.find(identifier)
        if pos >= 0:
            start = pos + len(identifier)
    j = line.find(value, start)
    if j < 0:
        j = line.find(value)
    return j > 0 and line[j - 1] in QUOTES


def compute_context(value: str, identifier: str, line: str, path: str) -> list[float]:
    ident = _ascii_lower(identifier)
    pw = any(k in ident for k in ("password", "passwd", "passphrase", "pwd"))
    sec = "secret" in ident and not pw
    tok = any(k in ident for k in ("token", "auth", "bearer")) and not pw and not sec
    key = "key" in ident and not (pw or sec or tok)
    compound = bool(identifier) and _alnum_lower(identifier) not in BASE_IDENTIFIERS
    fc = file_class(path)
    return [
        float(pw), float(sec), float(tok), float(key), float(compound),
        float(value_quoted(value, identifier, line)),
        float(fc == "code"), float(fc == "config"), float(fc == "doc"),
        float(is_test_path(path)),
        float("==" in line or "!=" in line),
        float(is_locale_path(path)),
        float(is_vendor_path(path)),
        float(is_hex_or_base64(value)),
        float(is_template_value(value)),
        float(" " in value),
    ]


LOCALE_MARKERS = ["/locale/", "/locales/", "/i18n/", "/l10n/", "/lang/", "/langs/", "/translations/", "/translation/"]
LOCALE_EXT = {".po", ".pot", ".xliff", ".xlf", ".strings", ".resx", ".arb"}
VENDOR_MARKERS = ["/vendor/", "/node_modules/", "/third_party/", "/third-party/", "/bower_components/",
                  "/static/js/libs/", "/static/js/lib/", "/js/vendor/"]


def is_locale_path(path: str) -> bool:
    p = "/" + _ascii_lower(path.replace("\\", "/"))
    if any(m in p for m in LOCALE_MARKERS):
        return True
    base = _basename(p)
    i = base.rfind(".")
    if i >= 0 and base[i:] in LOCALE_EXT:
        return True
    if base.startswith("messages_") and base.endswith(".properties"):
        mid = base[len("messages_"):len(base) - len(".properties")]
        return len(mid) in (2, 5)
    return False


def is_vendor_path(path: str) -> bool:
    p = "/" + _ascii_lower(path.replace("\\", "/"))
    return any(m in p for m in VENDOR_MARKERS) or p.endswith(".min.js")


def _go_trim_space(s: str) -> str:
    # Go strings.TrimSpace trims Unicode white space; ASCII set is enough for parity on our data
    return s.strip(" \t\n\r\v\f\u0085 ")


def is_hex_or_base64(value: str) -> bool:
    v = _go_trim_space(value).encode("utf-8")
    if len(v) >= 2 and v[0:1] in (b'"', b"'") and v[-1:] == v[0:1]:
        v = v[1:-1]
    core = v.rstrip(b"=")
    if len(core) < 16 or len(v) - len(core) > 2:
        return False
    hexok = b64 = True
    up = low = dig = False
    for c in core:
        is_dig = 48 <= c <= 57
        is_up = 65 <= c <= 90
        is_low = 97 <= c <= 122
        up, low, dig = up or is_up, low or is_low, dig or is_dig
        if not (is_dig or 97 <= c <= 102 or 65 <= c <= 70):
            hexok = False
        if not (is_dig or is_up or is_low or c in b"+/-_"):
            b64 = False
    if hexok and dig and (up or low) and len(v) == len(core):
        return True
    return b64 and up and low and dig


def is_template_value(value: str) -> bool:
    v = _go_trim_space(value)
    if not v:
        return False
    if any(m in v for m in ("{{", "}}", "${", "#{", "*{", "<%", "%>", "</")):
        return True
    return (v[0] == "{" and v[-1] == "}") or (v[0] == "<" and v[-1] == ">")


# --- identifier recovery for training data -------------------------------------------------
# The labeled findings store the line and the value, not the identifier. This is the same
# regex as hafiye's default assign rule (scanner/identifier.go) and recovers the identifier
# the value was assigned to.

_PREFIX = (r"(?:(?:api|app|access|admin|aws|azure|bearer|client|consumer|db|database|encryption|ftp|gcp|github|"
           r"gitlab|jwt|ldap|mail|master|mysql|oauth|pg|postgres|postgresql|private|redis|refresh|root|secret|"
           r"session|signing|smtp|ssh|user|webhook)[_.\-]?)?")
_IDS = "password|passwd|passphrase|secret|key|token|authorization|auth|pwd|sourcegraph|sgp"
_ASSIGN_RE = re.compile(
    r"(?i)(?:^|[^A-Za-z0-9_\-])(?:\"(P(?:I))\"|'(P(?:I))'|(P(?:I)))\s*(?::|===|==|=)\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s]+))"
    .replace("P", _PREFIX).replace("I", _IDS))
_LOOSE_RE = re.compile(r"(?i)[\"']?([\w.\-]*(?:" + _IDS + r"))[\"']?\s*(?::|===|==|=)\s*")


def recover_identifier(line: str, value: str) -> str:
    """Identifier that `value` was assigned to on `line`, or '' if not found."""
    for m in _ASSIGN_RE.finditer(line):
        ident = m.group(1) or m.group(2) or m.group(3)
        val = next((g for g in (m.group(4), m.group(5), m.group(6)) if g is not None), "")
        if val.strip() == value:
            return ident
    for m in _LOOSE_RE.finditer(line):
        rest = line[m.end():].lstrip("\"'`")
        if rest.startswith(value[:12]):
            return m.group(1)
    return ""
