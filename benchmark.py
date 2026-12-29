"""Head-to-head benchmark: classical vs Grover-amplified attack path search.

Run:
    python benchmark.py            # default sizes 6, 8, 10
    python benchmark.py 12         # single size
    python benchmark.py 8 0.01     # size + threshold
"""
import math
import sys
import time

from attack_graph import generate_attack_graph, enumerate_paths
from classical import best_path_dijkstra
from quantum import find_marked_paths_grover, optimal_iterations


def benchmark(n_nodes: int = 8, threshold: float = 0.01, seed: int = 42, shots: int = 2048):
    print(f"\n{'='*72}")
    print(f"  n_nodes={n_nodes}  threshold={threshold}  seed={seed}  shots={shots}")
    print(f"{'='*72}")

    ag = generate_attack_graph(n_nodes=n_nodes, edge_density=0.7, seed=seed)
    print(f"\nGraph: {ag.n_nodes} nodes, {ag.n_edges} edges")
    print(f"  Attacker start: node {ag.start}")
    print(f"  Compromise target: node {ag.target}")

    t0 = time.perf_counter()
    best_path, best_prob = best_path_dijkstra(ag)
    t_dijkstra_ms = (time.perf_counter() - t0) * 1000
    print(f"\n[Dijkstra]  max-probability single path:")
    print(f"  Path:  {best_path}")
    print(f"  P(success) = {best_prob:.6f}")
    print(f"  Time: {t_dijkstra_ms:.3f} ms")

    t0 = time.perf_counter()
    all_paths = enumerate_paths(ag, max_length=6)
    classical_marked = [(p, pr) for p, pr in all_paths if pr >= threshold]
    t_classical_ms = (time.perf_counter() - t0) * 1000
    print(f"\n[Classical brute-force]  paths with P >= {threshold}:")
    print(f"  Total simple paths: {len(all_paths)}")
    print(f"  Above threshold:    {len(classical_marked)}")
    print(f"  Classical queries:  O(N) = {len(all_paths)}")
    print(f"  Time: {t_classical_ms:.3f} ms")

    if not classical_marked:
        print(f"\n  No paths exceed threshold {threshold}. Try smaller threshold.")
        return

    t0 = time.perf_counter()
    quantum_marked, q_queries = find_marked_paths_grover(all_paths, threshold, shots=shots)
    t_quantum_ms = (time.perf_counter() - t0) * 1000

    classical_set = {tuple(p) for p, _ in classical_marked}
    quantum_set = {tuple(p) for p, _ in quantum_marked}
    overlap = len(classical_set & quantum_set)

    n_padded = 2 ** max(1, math.ceil(math.log2(max(len(all_paths), 2))))
    theoretical_q = optimal_iterations(n_padded, len(classical_marked))

    print(f"\n[Quantum Grover]  paths with P >= {threshold}:")
    print(f"  Found: {len(quantum_marked)}")
    print(f"  Overlap with classical: {overlap}/{len(classical_set)}")
    print(f"  Quantum oracle queries: {q_queries}")
    print(f"  Theoretical optimum: ~{theoretical_q} queries")
    print(f"  Simulation wall-time: {t_quantum_ms:.3f} ms")

    if q_queries > 0:
        speedup = len(all_paths) / q_queries
        print(f"\n[Result]  Quantum query speedup: {speedup:.2f}x in oracle-query model")
    print("  (Wall-clock favors classical at this scale; quantum advantage is in")
    print("   query complexity, visible at scales where classical enumeration becomes")
    print("   prohibitive — see README for next steps toward end-to-end advantage.)")


def main():
    args = sys.argv[1:]
    if not args:
        for n in [8, 10, 12]:
            benchmark(n_nodes=n, threshold=0.01, seed=42)
    elif len(args) == 1:
        benchmark(n_nodes=int(args[0]), threshold=0.01, seed=42)
    elif len(args) >= 2:
        benchmark(n_nodes=int(args[0]), threshold=float(args[1]), seed=42)


if __name__ == "__main__":
    main()
