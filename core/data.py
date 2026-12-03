"""Access to the dataset CSVs, which are shipped inside dataset/dataset.zip.

The labeled values come from public repositories and include many real-looking credentials,
so the CSVs are kept in a compressed archive instead of as plain files. A path such as
dataset/split/train.csv is read from disk if the file exists (for example after
`python -m zipfile -e dataset/dataset.zip dataset/` or after `main.py build`), and otherwise
from the archive member of the same name.
"""
import io
import os
import zipfile

DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
ARCHIVE = os.path.join(DATASET_DIR, "dataset.zip")


def _member(path):
    rel = os.path.relpath(os.path.abspath(path), DATASET_DIR).replace("\\", "/")
    if rel.startswith("../") or not os.path.exists(ARCHIVE):
        return None
    with zipfile.ZipFile(ARCHIVE) as z:
        return rel if rel in z.namelist() else None


def read_bytes(path):
    """Contents of a dataset file, from disk or from dataset.zip."""
    if not os.path.exists(path):
        m = _member(path)
        if m:
            with zipfile.ZipFile(ARCHIVE) as z:
                return z.read(m)
    with open(path, "rb") as f:
        return f.read()


def open_text(path):
    """Open a dataset CSV for reading (UTF-8, newline=''), from disk or from dataset.zip."""
    if not os.path.exists(path) and _member(path):
        return io.StringIO(read_bytes(path).decode("utf-8"), newline="")
    return open(path, newline="", encoding="utf-8")


def exists(path):
    return os.path.exists(path) or _member(path) is not None
