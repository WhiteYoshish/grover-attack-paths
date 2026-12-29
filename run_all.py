"""One-command reproducibility runner: tests + benchmarks + figure.

Run: python run_all.py [--skip-benchmarks] [--skip-figure]

Runs the full reproducibility pipeline:
  1. Correctness tests (10 of them, ~30 seconds)
  2. Structured oracle benchmarks (Hamming-weight, weighted, graph)
  3. Wall-clock timing study
  4. Re-generate figure.png from CSVs (requires existing CSV results;
     pass --regen-csvs to also re-run multiseed which takes ~5 minutes)
  5. Print summary of where outputs landed

Skips parts of the pipeline with the appropriate flags. Default behavior
is "everything fast" — runs tests and short demos, but skips the
multi-seed benchmarks unless requested.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
PYTHON = sys.executable


def run(label: str, args: list[str]) -> tuple[bool, float]:
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    t0 = time.perf_counter()
    result = subprocess.run([PYTHON] + args, cwd=HERE, capture_output=False)
    t = time.perf_counter() - t0
    ok = result.returncode == 0
    return ok, t


def main():
    skip_benchmarks = '--skip-benchmarks' in sys.argv
    skip_figure = '--skip-figure' in sys.argv
    regen_csvs = '--regen-csvs' in sys.argv

    results = []

    ok, t = run("Step 1: Correctness tests (10)", ['tests.py'])
    results.append(('tests.py', ok, t))

    if not skip_benchmarks:
        ok, t = run("Step 2a: Structured oracle (Hamming weight)", ['structured.py'])
        results.append(('structured.py', ok, t))

        ok, t = run("Step 2b: Structured oracle (weighted log-prob)",
                    ['structured_weighted.py'])
        results.append(('structured_weighted.py', ok, t))

        ok, t = run("Step 2c: Structured oracle (layered DAG)",
                    ['structured_graph.py'])
        results.append(('structured_graph.py', ok, t))

        ok, t = run("Step 3: Wall-clock timing study", ['timing.py'])
        results.append(('timing.py', ok, t))

    if regen_csvs:
        ok, t = run("Step 4a: Multi-seed synthetic benchmark (~3 min)",
                    ['multiseed.py'])
        results.append(('multiseed.py (synthetic)', ok, t))

        ok, t = run("Step 4b: Multi-seed real EPSS benchmark (~3 min)",
                    ['multiseed.py', '--epss'])
        results.append(('multiseed.py --epss', ok, t))

    if not skip_figure:
        ok, t = run("Step 5: Generate figure", ['visualize.py'])
        results.append(('visualize.py', ok, t))

    # Summary
    print(f"\n{'='*70}")
    print(f"  SUMMARY")
    print(f"{'='*70}")
    print(f"{'step':<40} {'status':>8} {'time':>10}")
    print('-' * 70)
    total_time = 0
    all_ok = True
    for step, ok, t in results:
        status = "PASS" if ok else "FAIL"
        all_ok = all_ok and ok
        total_time += t
        print(f"{step:<40} {status:>8} {t:>9.2f}s")
    print('-' * 70)
    print(f"{'TOTAL':<40} {'OK' if all_ok else 'FAIL':>8} {total_time:>9.2f}s")

    outputs = [
        HERE / 'figure.png',
        HERE / 'results.csv',
        HERE / 'results_epss.csv',
        HERE / 'results_large.csv',
        HERE / 'results_large_epss.csv',
        HERE / 'epss_pool.json',
    ]
    print(f"\nGenerated outputs:")
    for p in outputs:
        if p.exists():
            size_kb = p.stat().st_size / 1024
            print(f"  {p.name:<30} {size_kb:>10.1f} KB")
        else:
            print(f"  {p.name:<30} (not present)")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
