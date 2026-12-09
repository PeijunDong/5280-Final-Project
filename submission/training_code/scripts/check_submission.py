"""Local autograder-compatibility checks for the submission folder.

    python scripts/check_submission.py [--zip]

This is a LOCAL check, not the official Gradescope autograder. It:
  1. audits every import in the runtime files against the package whitelist
  2. copies the submission to a fresh temporary directory (no access to src/ or data/)
  3. in a separate isolated interpreter (python -I, network sockets disabled):
       - imports each entry file by path, checks no training / sklearn / plotting on import
       - runs each scheduler alone over all 366 supplied days with the official loop
       - checks shape (24, 1), finiteness, power and energy limits (tol 0 and 1e-7)
       - records total revenue and runtime vs the 30 x D second limit
  4. with --zip, writes submission.zip (entry files at the zip root)
"""
import argparse
import ast
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submission"
WHITELIST = {"numpy", "scipy", "pandas", "cvxpy", "sklearn", "matplotlib", "torch", "tensorflow", "keras"}
STDLIB = set(getattr(sys, "stdlib_module_names", ())) or {
    "os", "sys", "json", "math", "time", "warnings", "dataclasses", "__future__", "typing", "pathlib",
    "csv", "functools", "itertools", "collections"}

HARNESS = r'''
import importlib.util, json, socket, sys, time
import numpy as np

class _NoNet(socket.socket):
    def __init__(self, *a, **k):
        raise RuntimeError("network access attempted")
socket.socket = _NoNet

folder, kind, data_dir = sys.argv[1], sys.argv[2], sys.argv[3]
eta = 1.0 if kind == "lossless" else 0.95
before = set(sys.modules)
t0 = time.perf_counter()
spec = importlib.util.spec_from_file_location("schedule_" + kind, f"{folder}/schedule_{kind}.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
import_s = time.perf_counter() - t0
fn = getattr(mod, "schedule_" + kind)
heavy_on_import = sorted(m for m in set(sys.modules) - before if m.split(".")[0] in ("sklearn", "matplotlib", "torch", "tensorflow"))

import csv
def read(p):
    rows = list(csv.DictReader(open(p)))
    k = ["month","day_of_month","day_of_week","da_net_load_forecast_mw","realized_net_load_mw","da_price_usd_per_mwh"]
    return np.array([[float(r[c]) for c in k] for r in rows]).reshape(-1, 24, 6)
a = np.concatenate([read(f"{data_dir}/initial_history.csv"), read(f"{data_dir}/training_data.csv")])
D = len(a) - 7
s, total, worst0 = 5.0, 0.0, 0.0
t0 = time.perf_counter()
for k, i in enumerate(range(7, len(a))):
    hist = list(range(i - 1, i - 8, -1))
    out = fn(int(a[i,0,0]), int(a[i,0,1]), int(a[i,0,2]), s, D - 1 - k,
             a[i,:,3].reshape(24,1).copy(), a[hist,:,3].T.copy(), a[hist,:,4].T.copy(), a[hist,:,5].T.copy())
    arr = np.asarray(out)
    assert arr.shape == (24, 1), f"day {k}: shape {arr.shape}"
    assert arr.dtype.kind == "f" and np.all(np.isfinite(arr)), f"day {k}: non-finite"
    p = arr.reshape(-1)
    worst0 = max(worst0, float(np.max(np.abs(p))) - 2.5)
    for x in p:
        s = s + eta * max(x, 0.0) + min(x, 0.0) / eta
        worst0 = max(worst0, s - 5.0, -s)
    total -= float(a[i,:,5] @ p)
run_s = time.perf_counter() - t0
heavy_after = sorted(m for m in sys.modules if m.split(".")[0] in ("sklearn", "matplotlib", "torch", "tensorflow"))
print(json.dumps({"kind": kind, "days": D, "total_revenue": total, "max_violation": worst0,
                  "feasible_tol0": worst0 <= 0.0, "feasible_tol1e-7": worst0 <= 1e-7,
                  "import_s": import_s, "run_s": run_s, "limit_s": 30.0 * D,
                  "heavy_modules_on_import": heavy_on_import, "heavy_modules_after_run": heavy_after,
                  "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                  "python": sys.version.split()[0]}))
'''


def runtime_files():
    return [p for p in SUB.rglob("*.py") if "training_code" not in p.parts]


def audit_imports():
    rows, bad = [], []
    local = {"pto_runtime"}
    for path in runtime_files():
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module]
            for n in names:
                top = n.split(".")[0]
                cat = ("stdlib" if top in STDLIB else "whitelist" if top in WHITELIST
                       else "local" if top in local else "NOT ALLOWED")
                rows.append((str(path.relative_to(SUB)), n, cat))
                if cat == "NOT ALLOWED":
                    bad.append((str(path.relative_to(SUB)), n))
    return rows, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="store_true")
    args = ap.parse_args()
    report = {}
    rows, bad = audit_imports()
    report["import_audit"] = sorted(set(rows))
    report["import_violations"] = bad
    print("import audit:", "OK" if not bad else f"VIOLATIONS {bad}")
    for f in ["schedule_lossless.py", "schedule_lossy.py", "submission_config.json",
              "models/lossless.npz", "models/lossy.npz"]:
        assert (SUB / f).exists(), f"missing {f}"
    with tempfile.TemporaryDirectory() as tmp:
        dst = Path(tmp) / "sub"
        shutil.copytree(SUB, dst, ignore=shutil.ignore_patterns("training_code", "__pycache__"))
        data_dir = Path(tmp) / "data"
        shutil.copytree(ROOT / "data", data_dir)
        harness = Path(tmp) / "harness.py"
        harness.write_text(HARNESS)
        for kind in ("lossless", "lossy"):
            res = subprocess.run([sys.executable, "-I", str(harness), str(dst), kind, str(data_dir)],
                                 cwd=tmp, capture_output=True, text=True, timeout=30 * 366)
            if res.returncode != 0:
                print(res.stderr)
                raise SystemExit(f"{kind}: harness failed")
            r = json.loads(res.stdout.strip().splitlines()[-1])
            if res.stderr.strip():
                r["stderr_tail"] = res.stderr.strip().splitlines()[-3:]
            report[kind] = r
            print(f"{kind}: {r['days']} days, revenue ${r['total_revenue']:,.2f}, max violation "
                  f"{r['max_violation']:.2e}, import {r['import_s']:.2f}s, run {r['run_s']:.1f}s "
                  f"(limit {r['limit_s']:.0f}s), heavy-on-import {r['heavy_modules_on_import']}, "
                  f"heavy-after-run {r['heavy_modules_after_run']}")
    out = ROOT / "results" / "submission_check.json"
    out.write_text(json.dumps(report, indent=2))
    print("report:", out)
    if args.zip:
        z = ROOT / "submission.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(SUB.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store":
                    zf.write(p, p.relative_to(SUB))
        print("wrote", z)


if __name__ == "__main__":
    main()
