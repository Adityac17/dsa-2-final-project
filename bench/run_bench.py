"""
Benchmark driver.  Every measurement is a fresh process of build/phrasefinder,
so peak-memory numbers are not polluted by earlier runs.

Experiments
  E1 scaling  : 4 datasets x 3 approaches x n = 1k..1M, L = 10
  E2 min-len  : natural text, n = 100k, L = 2..80
  E3 queries  : natural text, n = 10k..1M, 2000 count queries of length 10
Each point = median of REPS runs.  A run that exceeds TIMEOUT seconds is
recorded as a timeout and larger sizes are skipped for that approach.
All approaches must return identical results (fingerprint check), otherwise
the script stops - correctness is checked before any timing is trusted.

Usage: .venv/bin/python bench/run_bench.py [--quick]
"""
import argparse
import csv
import os
import platform
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
import gen_data  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "phrasefinder")
DATA = os.path.join(ROOT, "data", "generated")
RES = os.path.join(ROOT, "results")
ALGOS = ["baseline", "sa-naive", "sa"]
BENCH_COLS = ["algo", "n", "L", "build_ms", "extract_ms", "total_ms", "repeats", "peak_rss_delta",
              "index_bytes", "rounds", "comparisons", "levels", "hashed_chars", "peak_map_entries",
              "fingerprint"]


def run(args, timeout):
    try:
        out = subprocess.run([BIN] + args, capture_output=True, text=True, timeout=timeout, check=True)
        return out.stdout.strip().splitlines()[-1]
    except subprocess.TimeoutExpired:
        return None


def bench_point(path, algo, L, reps, timeout):
    rows = []
    for _ in range(reps):
        line = run(["bench", path, "--algo", algo, "--min", str(L)], timeout)
        if line is None:
            return None
        rows.append(dict(zip(BENCH_COLS, line.split(","))))
    # median by total time; keep that run's other fields, but median memory too
    rows.sort(key=lambda r: float(r["total_ms"]))
    med = dict(rows[len(rows) // 2])
    for key in ("build_ms", "extract_ms", "total_ms"):
        med[key] = f"{statistics.median(float(r[key]) for r in rows):.4f}"
    med["peak_rss_delta"] = str(int(statistics.median(int(r["peak_rss_delta"]) for r in rows)))
    med["runs"] = reps
    return med


def environment():
    def sh(cmd):
        try:
            return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()
        except Exception:
            return "?"
    return {
        "machine": platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "cpu": sh("sysctl -n machdep.cpu.brand_string") or platform.processor(),
        "memory_bytes": sh("sysctl -n hw.memsize"),
        "compiler": sh("c++ --version | head -1"),
        "flags": "-std=c++17 -O2",
        "python": platform.python_version(),
    }


def e1_scaling(sizes, reps, timeout, L=10):
    out = []
    for ds in gen_data.GENERATORS:
        for algo in ALGOS:
            dead = False
            for n in sizes:
                if dead:
                    out.append({"dataset": ds, "algo": algo, "n": n, "L": L, "status": "skipped"})
                    continue
                r = bench_point(gen_data.path_for(DATA, ds, n), algo, L, reps, timeout)
                if r is None:
                    dead = True
                    out.append({"dataset": ds, "algo": algo, "n": n, "L": L, "status": f"timeout>{timeout}s"})
                    print(f"  {ds:9s} {algo:8s} n={n:>8} TIMEOUT", flush=True)
                    continue
                r.update({"dataset": ds, "status": "ok"})
                out.append(r)
                print(f"  {ds:9s} {algo:8s} n={n:>8} {float(r['total_ms']):10.2f} ms  "
                      f"repeats={r['repeats']}", flush=True)
    # correctness gate: every approach that finished must agree
    by_key = {}
    for r in out:
        if r["status"] == "ok":
            by_key.setdefault((r["dataset"], r["n"]), set()).add((r["repeats"], r["fingerprint"]))
    bad = [k for k, v in by_key.items() if len(v) > 1]
    if bad:
        sys.exit(f"RESULT MISMATCH between approaches at {bad}")
    print(f"  fingerprint check: all approaches agree on {len(by_key)} (dataset, n) points")
    for r in out:
        r["agree"] = "yes" if r["status"] == "ok" else ""
    return out


def e2_minlen(reps, timeout, n=100000):
    out = []
    for L in [2, 5, 10, 20, 40, 80]:
        fps = set()
        for algo in ALGOS:
            r = bench_point(gen_data.path_for(DATA, "natural", n), algo, L, reps, timeout)
            if r is None:
                out.append({"dataset": "natural", "algo": algo, "n": n, "L": L, "status": "timeout"})
                continue
            fps.add(r["fingerprint"])
            r.update({"dataset": "natural", "status": "ok"})
            out.append(r)
            print(f"  L={L:>3} {algo:8s} {float(r['total_ms']):10.2f} ms repeats={r['repeats']}", flush=True)
        if len(fps) > 1:
            sys.exit(f"RESULT MISMATCH at L={L}")
    return out


def e3_queries(sizes, reps, timeout, Q=2000, m=10):
    out = []
    for n in sizes:
        rows = []
        for rep in range(reps):
            line = run(["qbench", gen_data.path_for(DATA, "natural", n), "--queries", str(Q),
                        "--m", str(m), "--seed", str(100 + rep)], timeout)
            if line is None:
                break
            rows.append(line.split(","))
        if not rows:
            continue
        build = statistics.median(float(r[3]) for r in rows)
        saq = statistics.median(float(r[4]) for r in rows)
        nq = statistics.median(float(r[5]) for r in rows)
        agree = all(r[7] == "1" for r in rows)
        breakeven = build * 1000.0 / (nq - saq) if nq > saq else float("inf")
        out.append({"n": n, "queries": Q, "m": m, "build_ms": f"{build:.4f}", "sa_query_us": f"{saq:.4f}",
                    "naive_query_us": f"{nq:.4f}", "speedup": f"{nq / saq:.1f}",
                    "breakeven_queries": f"{breakeven:.1f}", "agree": "yes" if agree else "NO"})
        print(f"  n={n:>8} build={build:8.2f} ms  sa={saq:8.3f} us  naive={nq:10.2f} us  "
              f"break-even={breakeven:.1f} queries", flush=True)
        if not agree:
            sys.exit("query count mismatch")
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small sizes, 1 rep (smoke test)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=20.0)
    a = ap.parse_args()
    sizes = [1000, 2000, 5000, 10000] if a.quick else gen_data.DEFAULT_SIZES
    reps = 1 if a.quick else a.reps

    if not os.path.exists(BIN):
        sys.exit("build first: make")
    os.makedirs(RES, exist_ok=True)
    print("generating datasets ...", flush=True)
    gen_data.generate(DATA, gen_data.DEFAULT_SIZES)

    env = environment()
    with open(os.path.join(RES, "environment.txt"), "w") as f:
        for k, v in env.items():
            f.write(f"{k}: {v}\n")
        f.write(f"reps per point: {reps} (median reported); timeout per run: {a.timeout}s\n")

    print("E1 scaling ...", flush=True)
    write_csv(os.path.join(RES, "scaling.csv"), e1_scaling(sizes, reps, a.timeout))
    print("E2 minimum length sweep ...", flush=True)
    write_csv(os.path.join(RES, "minlen.csv"), e2_minlen(reps, a.timeout, n=10000 if a.quick else 100000))
    print("E3 queries ...", flush=True)
    qsizes = [s for s in sizes if s >= 10000] or sizes
    write_csv(os.path.join(RES, "queries.csv"), e3_queries(qsizes, reps, a.timeout))
    print("done -> results/*.csv ; now run bench/plot.py", flush=True)


if __name__ == "__main__":
    main()
