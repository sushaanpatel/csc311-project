"""Pre-submission checks for pred.py (course rules + Nov 24 announcement).

    python tools/check_pred.py path/to/submission_dir [--python path/to/clean/python]
                               [--reference forest/artifacts/forest_reference.csv]

The submission dir holds pred.py and every file it loads. Checks:
  1. imports: only the standard library, numpy, pandas, and .py files inside the submission dir
  2. size: all files in the submission dir total <= 10 MB
  3. format: predict_all(csv) returns one valid label per row for a CSV with NO id and NO label
     column (how the staff test set looks), and for one that still has them
  4. edge cases: blank answers, unseen words/options, unparseable pay, an all-blank row
  5. speed: 60 rows in under 60 s, in a fresh interpreter
  6. optional parity: labels equal a reference file (columns: row, expected), where `row` is the
     0-based row index in the official training CSV and `expected` is sklearn's prediction

Use --python with an interpreter that has ONLY numpy and pandas to prove no other package is needed:
    py -3.12 -m venv .venv-clean && .venv-clean/Scripts/python -m pip install numpy pandas
"""
import argparse
import ast
import json
import os
import subprocess
import sys
import tempfile

import pandas as pd

DATA = "csc311_project_training_202609.csv"
LABELS = {"Baseball", "Basketball", "Soccer"}
ALLOWED_THIRD_PARTY = {"numpy", "pandas"}
SIZE_LIMIT = 10 * 1024 * 1024
RUNNER = """
import json, sys, time
sys.path.insert(0, {dir!r})
from pred import predict_all
t0 = time.time()
out = predict_all({csv!r})
print(json.dumps({{"seconds": time.time() - t0, "preds": [str(p) for p in out]}}))
"""

results = []


def report(ok, name, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def _local_module_names(sub_dir):
    """Root .py stems plus package dirs that contain .py files (e.g. forest/)."""
    local = set()
    for name in os.listdir(sub_dir):
        path = os.path.join(sub_dir, name)
        if name.endswith(".py") and os.path.isfile(path):
            local.add(name[:-3])
        elif os.path.isdir(path) and name != "__pycache__":
            has_py = any(
                f.endswith(".py")
                for root, dirs, files in os.walk(path)
                for f in files
                if "__pycache__" not in root
            )
            if has_py:
                local.add(name)
    return local


def _iter_submission_py(sub_dir):
    """All .py files under the submission dir (skip __pycache__)."""
    for root, dirs, files in os.walk(sub_dir):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(root, f)


def check_imports(sub_dir):
    local = _local_module_names(sub_dir)
    allowed = sys.stdlib_module_names | ALLOWED_THIRD_PARTY | local
    bad = set()
    for path in _iter_submission_py(sub_dir):
        rel = os.path.relpath(path, sub_dir)
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module and
                     node.level == 0 else [])
            for n in names:
                top = n.split(".")[0]
                if top not in allowed:
                    bad.add(f"{rel} imports {top}")
    report(not bad, "imports (stdlib, numpy, pandas, local only)", "; ".join(sorted(bad)))


def check_size(sub_dir):
    total = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(sub_dir)
                for f in fs if "__pycache__" not in r)
    report(total <= SIZE_LIMIT, "total size <= 10 MB", f"{total / 1e6:.2f} MB")


def run_pred(python, sub_dir, df, tmp, name):
    """Write df to CSV, call predict_all in a fresh process. Returns (preds, seconds) or None."""
    csv = os.path.join(tmp, name.split(" ")[0].strip(",") + ".csv")
    df.to_csv(csv, index=False)
    code = RUNNER.format(dir=os.path.abspath(sub_dir), csv=csv)
    try:
        p = subprocess.run([python, "-c", code], cwd=sub_dir, capture_output=True, text=True,
                           timeout=120)
    except subprocess.TimeoutExpired:
        report(False, name, "timed out after 120 s")
        return None
    if p.returncode != 0:
        report(False, name, "crashed: " + p.stderr.strip().splitlines()[-1][:200])
        return None
    out = json.loads(p.stdout.strip().splitlines()[-1])
    return out["preds"], out["seconds"]


def check_output(name, got, n):
    if got is None:
        return False
    preds, _ = got
    ok = len(preds) == n and set(preds) <= LABELS
    report(ok, name, f"{len(preds)} predictions for {n} rows" +
           ("" if set(preds) <= LABELS else f", bad labels {sorted(set(preds) - LABELS)[:3]}"))
    return ok


def edge_rows(raw):
    """Edge-case rows built from real rows (header text unchanged, id/label dropped)."""
    cols = list(raw.columns)
    text_cols = [cols[8], cols[9], cols[10], cols[11]]          # food, colour, song, feel
    multi_cols = [cols[5], cols[6], cols[7]]                    # where, seasons, music
    rows = raw.iloc[:6].astype(object)          # object dtype so text can go in numeric cols
    rows.loc[rows.index[0], text_cols] = ""
    rows.loc[rows.index[1], text_cols] = "zxqv blorptastic quuxwords"
    rows.loc[rows.index[2], multi_cols] = "Moon base,Underwater"
    rows.loc[rows.index[3], cols[12]] = "a lot, maybe €50 or 100-200-300"
    rows.loc[rows.index[4], cols[1]] = "not sure"
    rows.loc[rows.index[5], cols[1]:cols[12]] = ""
    return rows.drop(columns=[cols[0], cols[-1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission_dir")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--reference", help="CSV with columns row, expected")
    a = ap.parse_args()
    assert os.path.exists(os.path.join(a.submission_dir, "pred.py")), "no pred.py in that folder"

    raw = pd.read_csv(DATA)
    id_col, label_col = raw.columns[0], raw.columns[-1]
    check_imports(a.submission_dir)
    check_size(a.submission_dir)

    with tempfile.TemporaryDirectory() as tmp:
        sample = raw.sample(60, random_state=311)
        no_id = sample.drop(columns=[id_col, label_col])
        name = "60 rows, no id/label columns (staff test format)"
        got = run_pred(a.python, a.submission_dir, no_id, tmp, name)
        if check_output(name, got, 60):
            report(got[1] < 60, "speed: 60 rows under 60 s", f"{got[1]:.2f} s inside predict_all")
        for name, frame, n in [("60 rows, with id and label columns", sample, 60),
                               ("edge cases (blanks, unseen words/options, bad pay, all-blank row)",
                                edge_rows(raw), 6)]:
            check_output(name, run_pred(a.python, a.submission_dir, frame, tmp, name), n)

        if a.reference:
            ref = pd.read_csv(a.reference)
            rows = raw.iloc[ref["row"]].drop(columns=[id_col, label_col])
            name = f"reference rows ({len(ref)})"
            got = run_pred(a.python, a.submission_dir, rows, tmp, name)
            if check_output(name, got, len(ref)):
                wrong = int((pd.Series(got[0]) != ref["expected"].astype(str).values).sum())
                report(wrong == 0, "parity with sklearn reference", f"{wrong} of {len(ref)} differ")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
