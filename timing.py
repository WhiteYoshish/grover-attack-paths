"""Wall-clock timing study: structured oracle vs brute-force oracle vs classical.

Paper Section 4.1 acknowledged that wall-clock favors classical at session-MVP
scales. This module produces the actual measured numbers: end-to-end wall-clock
for (a) classical brute-force path enumeration + threshold filter, (b) brute-
force quantum oracle Grover on Aer, and (c) structured oracle Grover on Aer,
across the same problem sizes.

What this measures:
  - Classical wall-clock = NetworkX enumerate_paths + linear scan
  - Aer wall-clock = transpile time + simulation time + measurement decode
  - Aer wall-clock is NOT the same as "real quantum computer wall-clock"; it's
    classical simulation of a quantum circuit. The genuine quantum advantage is
    in *circuit gate count* (already measured) and in eventual hardware
    deployment — not in beating Aer's classical simulation time.

The point of this measurement: be precise about what each axis tells you.
"""
import math
import time
import statistics
from qiskit import transpile
from qiskit_aer import AerSimulator

from structured import (
    build_structured_grover, build_bruteforce_grover, optimal_iterations,
)


BASIS = ['h', 'x', 'z', 'cx', 'ccx', 's', 'sdg', 't', 'tdg', 'rz', 'sx']


def time_classical_enum(d: int, k_threshold: int) -> tuple[float, int]:
    """Classical brute force: enumerate all 2^d paths, filter by Hamming weight."""
    t0 = time.perf_counter()
    marked = []
    for idx in range(2 ** d):
        if bin(idx).count('1') >= k_threshold:
            marked.append(idx)
    t = time.perf_counter() - t0
    return t, len(marked)


def time_bruteforce_grover(d: int, k_threshold: int, shots: int = 1024) -> dict:
    """Build + transpile + simulate brute-force-oracle Grover."""
    M = sum(math.comb(d, w) for w in range(k_threshold, d + 1))
    k = optimal_iterations(d, k_threshold)
    if k == 0:
        return {'gates': 0, 't_build': 0, 't_transpile': 0, 't_simulate': 0,
                't_total': 0, 'M': M, 'iter': 0}

    t0 = time.perf_counter()
    qc = build_bruteforce_grover(d, k_threshold, k)
    t_build = time.perf_counter() - t0

    sim = AerSimulator()
    t0 = time.perf_counter()
    qc_t = transpile(qc, basis_gates=BASIS, optimization_level=1)
    t_transpile = time.perf_counter() - t0

    t0 = time.perf_counter()
    sim.run(qc_t, shots=shots).result().get_counts()
    t_simulate = time.perf_counter() - t0

    return {
        'gates': sum(qc_t.count_ops().values()),
        't_build': t_build,
        't_transpile': t_transpile,
        't_simulate': t_simulate,
        't_total': t_build + t_transpile + t_simulate,
        'M': M,
        'iter': k,
    }


def time_structured_grover(d: int, k_threshold: int, shots: int = 1024) -> dict:
    """Build + transpile + simulate structured-oracle Grover."""
    M = sum(math.comb(d, w) for w in range(k_threshold, d + 1))
    k = optimal_iterations(d, k_threshold)
    if k == 0:
        return {'gates': 0, 't_build': 0, 't_transpile': 0, 't_simulate': 0,
                't_total': 0, 'M': M, 'iter': 0}

    t0 = time.perf_counter()
    qc = build_structured_grover(d, k_threshold, k)
    t_build = time.perf_counter() - t0

    sim = AerSimulator()
    t0 = time.perf_counter()
    qc_t = transpile(qc, basis_gates=BASIS, optimization_level=1)
    t_transpile = time.perf_counter() - t0

    t0 = time.perf_counter()
    sim.run(qc_t, shots=shots).result().get_counts()
    t_simulate = time.perf_counter() - t0

    return {
        'gates': sum(qc_t.count_ops().values()),
        't_build': t_build,
        't_transpile': t_transpile,
        't_simulate': t_simulate,
        't_total': t_build + t_transpile + t_simulate,
        'M': M,
        'iter': k,
    }


def benchmark(cases=None, repeats=3):
    if cases is None:
        cases = [(5, 4), (6, 5), (7, 5), (8, 6), (9, 7), (10, 8), (11, 8)]

    print(f"\n{'d':>3} {'k':>3} {'M':>5} {'iter':>4} "
          f"{'classical (ms)':>15} {'brute Aer (ms)':>16} {'struct Aer (ms)':>17} "
          f"{'brute gates':>12} {'struct gates':>13} {'gate ratio':>11}")
    print("-" * 130)

    rows = []
    for d, k in cases:
        # Multiple repeats to reduce noise
        classical_times = []
        brute_results = []
        struct_results = []
        for _ in range(repeats):
            t_c, M_c = time_classical_enum(d, k)
            classical_times.append(t_c)
            br = time_bruteforce_grover(d, k)
            brute_results.append(br)
            sr = time_structured_grover(d, k)
            struct_results.append(sr)

        t_classical = statistics.median(classical_times) * 1000
        t_brute_total = statistics.median(r['t_total'] for r in brute_results) * 1000
        t_struct_total = statistics.median(r['t_total'] for r in struct_results) * 1000
        gates_brute = brute_results[0]['gates']
        gates_struct = struct_results[0]['gates']
        M = brute_results[0]['M']
        it = brute_results[0]['iter']
        gate_ratio = gates_brute / max(gates_struct, 1)

        row = {
            'd': d, 'k': k, 'M': M, 'iter': it,
            't_classical_ms': t_classical,
            't_brute_aer_ms': t_brute_total,
            't_struct_aer_ms': t_struct_total,
            'gates_brute': gates_brute,
            'gates_struct': gates_struct,
            'gate_ratio': gate_ratio,
        }
        rows.append(row)
        print(f"{d:>3} {k:>3} {M:>5} {it:>4} "
              f"{t_classical:>14.4f}  {t_brute_total:>15.1f}  {t_struct_total:>16.1f}  "
              f"{gates_brute:>12} {gates_struct:>13} {gate_ratio:>10.1f}x")

    return rows


if __name__ == "__main__":
    print("Wall-clock vs gate-count timing study\n")
    print("Each row is median of 3 repeats. All times in ms.\n")
    print("Note: 'Aer' columns measure CLASSICAL simulation of quantum circuit,")
    print("      not a real quantum computer. Gate ratio is the quantum-relevant metric.")
    benchmark()
