"""Multi-seed statistical benchmark: replace point estimates with distributions.

Runs the benchmark across many independent random seeds for each graph size
and reports mean ± std for: total paths, marked paths, M/N ratio, quantum
queries, query-complexity speedup, and Grover recall.

Saves results to results.csv so re-plotting doesn't require re-running.
"""
import csv
import math
import time
from pathlib import Path

from attack_graph import generate_attack_graph, enumerate_paths
from quantum import find_marked_paths_grover, optimal_iterations


def run_one(
    n_nodes: int,
    seed: int,
    threshold: float,
    shots: int = 1024,
    use_real_epss: bool = False,
) -> dict | None:
    """Single benchmark run. Returns None if no marked paths exist."""
    ag = generate_attack_graph(
        n_nodes=n_nodes, edge_density=0.7, seed=seed, use_real_epss=use_real_epss
    )
    t0 = time.perf_counter()
    all_paths = enumerate_paths(ag, max_length=6)
    classical_marked = [(p, pr) for p, pr in all_paths if pr >= threshold]
    t_classical_ms = (time.perf_counter() - t0) * 1000

    if not classical_marked:
        return None

    t0 = time.perf_counter()
    quantum_marked, q_queries = find_marked_paths_grover(all_paths, threshold, shots=shots)
    t_quantum_ms = (time.perf_counter() - t0) * 1000

    classical_set = {tuple(p) for p, _ in classical_marked}
    quantum_set = {tuple(p) for p, _ in quantum_marked}
    overlap = len(classical_set & quantum_set)
    recall = overlap / len(classical_set)

    n_padded = 2 ** max(1, math.ceil(math.log2(max(len(all_paths), 2))))
    theoretical_q = optimal_iterations(n_padded, len(classical_marked))

    return {
        'n_nodes': n_nodes,
        'seed': seed,
        'edge_dist': 'real_epss' if use_real_epss else 'beta_synthetic',
        'total_paths': len(all_paths),
        'marked_paths': len(classical_marked),
        'm_over_n': len(classical_marked) / len(all_paths),
        'classical_queries': len(all_paths),
        'quantum_queries': q_queries,
        'theoretical_q': theoretical_q,
        'query_speedup': len(all_paths) / max(q_queries, 1),
        'recall': recall,
        'ms_classical': t_classical_ms,
        'ms_quantum': t_quantum_ms,
    }


def run_multiseed(
    sizes: list[int],
    n_seeds: int = 20,
    threshold: float = 0.01,
    shots: int = 1024,
    output_csv: str = 'results.csv',
    use_real_epss: bool = False,
) -> list[dict]:
    """Run benchmark across (size, seed) combinations, save to CSV."""
    results = []
    total = len(sizes) * n_seeds
    done = 0
    for n in sizes:
        for seed in range(n_seeds):
            done += 1
            try:
                row = run_one(n, seed, threshold, shots, use_real_epss=use_real_epss)
                if row is not None:
                    results.append(row)
                    print(f"  [{done}/{total}] n={n} seed={seed}: "
                          f"M={row['marked_paths']}/{row['total_paths']} "
                          f"speedup={row['query_speedup']:.1f}x recall={row['recall']:.0%}")
                else:
                    print(f"  [{done}/{total}] n={n} seed={seed}: no marked paths, skipping")
            except Exception as e:
                print(f"  [{done}/{total}] n={n} seed={seed}: ERROR {e}")

    if results:
        out_path = Path(output_csv)
        with out_path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nWrote {len(results)} rows to {out_path.resolve()}")

    return results


def summarize(results: list[dict]) -> None:
    """Print mean ± std for each metric, grouped by n_nodes."""
    from collections import defaultdict
    import statistics

    by_size = defaultdict(list)
    for r in results:
        by_size[r['n_nodes']].append(r)

    print(f"\n{'n':<4} {'#seeds':<7} {'paths (mean±sd)':<22} {'marked':<18} "
          f"{'speedup (mean±sd)':<22} {'recall (mean±sd)':<20}")
    print("-" * 95)

    for n in sorted(by_size):
        rows = by_size[n]
        paths = [r['total_paths'] for r in rows]
        marked = [r['marked_paths'] for r in rows]
        speedup = [r['query_speedup'] for r in rows]
        recall = [r['recall'] for r in rows]

        def fmt(vals):
            if len(vals) < 2:
                return f"{vals[0]:.1f}"
            return f"{statistics.mean(vals):.1f} ± {statistics.stdev(vals):.1f}"

        print(f"{n:<4} {len(rows):<7} {fmt(paths):<22} {fmt(marked):<18} "
              f"{fmt(speedup):<22} {fmt(recall):<20}")


if __name__ == "__main__":
    import sys

    use_real = '--epss' in sys.argv
    large = '--large' in sys.argv

    if large:
        sizes = [16, 18]
        n_seeds = 8
        csv_out = 'results_large_epss.csv' if use_real else 'results_large.csv'
        print(f"Large-scale multi-seed: sizes={sizes}, {n_seeds} seeds each "
              f"({'real EPSS' if use_real else 'synthetic'})")
    elif use_real:
        sizes = [6, 8, 10, 12, 14]
        n_seeds = 15
        csv_out = 'results_epss.csv'
        print(f"Multi-seed benchmark with REAL EPSS edge weights")
        print(f"  sizes={sizes}, {n_seeds} seeds each, threshold=0.01")
    else:
        sizes = [6, 8, 10, 12, 14]
        n_seeds = 15
        csv_out = 'results.csv'
        print(f"Multi-seed benchmark with synthetic Beta(2,5) edge weights")
        print(f"  sizes={sizes}, {n_seeds} seeds each, threshold=0.01")

    results = run_multiseed(sizes, n_seeds=n_seeds, threshold=0.01,
                            output_csv=csv_out, use_real_epss=use_real)
    summarize(results)
