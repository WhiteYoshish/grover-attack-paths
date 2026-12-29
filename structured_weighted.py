"""Weighted structured oracle: actual path-probability evaluation, not Hamming weight.

Extends structured.py from "Hamming weight >= k" (a stand-in for path probability)
to the real predicate: "cumulative path probability >= threshold".

Architecture matches structured.py exactly:
  1. Compute quantized -log(cumulative prob) into accumulator register.
  2. Phase-flip accumulator values <= quantize(-log threshold).
  3. Uncompute the accumulator.

The only differences from structured.py:
  - Instead of `add 1 if path bit is set`, we add quantize(-log p_left) when
    the bit is 0 (left choice) and quantize(-log p_right) when it's 1.
  - The threshold comparison is inverted: marked = LOW -log = HIGH prob.

This is the "mechanical extension" referenced in paper.md Section 5.3 — same
architecture, just with weighted addition instead of unit addition.
"""
import math
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

from structured import (
    increment_controlled, decrement_controlled,
    threshold_phase_flip, diffusion,
)


def quantize_neg_log(p: float, max_val: int = 15) -> int:
    """Quantize -log2(p) to an integer in [0, max_val]."""
    if p <= 0:
        return max_val
    val = -math.log2(p)
    return min(max_val, max(0, round(val)))


def add_constant_controlled(qc: QuantumCircuit, counter, control, value: int) -> None:
    """counter += value if control == |1>. Implemented as `value` increments."""
    for _ in range(value):
        increment_controlled(qc, counter, control)


def sub_constant_controlled(qc: QuantumCircuit, counter, control, value: int) -> None:
    """counter -= value if control == |1>. Inverse of add_constant_controlled."""
    for _ in range(value):
        decrement_controlled(qc, counter, control)


def neg_log_accumulate(qc: QuantumCircuit, path_qubits, counter, log_table) -> None:
    """For each path bit, add the appropriate -log probability.

    log_table[i] = (val_if_zero, val_if_one) for path bit i, both integers.
    """
    for i, pq in enumerate(path_qubits):
        val_zero, val_one = log_table[i]
        # Add val_one if bit is 1 (controlled by bit directly)
        add_constant_controlled(qc, counter, pq, val_one)
        # Add val_zero if bit is 0 (flip, controlled-add, flip back)
        qc.x(pq)
        add_constant_controlled(qc, counter, pq, val_zero)
        qc.x(pq)


def neg_log_accumulate_uncompute(qc: QuantumCircuit, path_qubits, counter, log_table) -> None:
    """Inverse of neg_log_accumulate: subtract in reverse order."""
    for i, pq in reversed(list(enumerate(path_qubits))):
        val_zero, val_one = log_table[i]
        qc.x(pq)
        sub_constant_controlled(qc, counter, pq, val_zero)
        qc.x(pq)
        sub_constant_controlled(qc, counter, pq, val_one)


def threshold_phase_flip_below_or_equal(qc: QuantumCircuit, counter, threshold: int) -> None:
    """Phase-flip basis states |v> of counter where v <= threshold.

    Marked = low -log(prob) = high cumulative probability.
    """
    n = len(counter)
    for val in range(0, min(threshold + 1, 2 ** n)):
        zero_qubits = [i for i in range(n) if not ((val >> i) & 1)]
        for q in zero_qubits:
            qc.x(counter[q])
        if n == 1:
            qc.z(counter[0])
        elif n == 2:
            qc.cz(counter[0], counter[1])
        else:
            qc.h(counter[n - 1])
            qc.mcx(list(counter[:n - 1]), counter[n - 1])
            qc.h(counter[n - 1])
        for q in zero_qubits:
            qc.x(counter[q])


def weighted_structured_oracle(qc: QuantumCircuit, path_qubits, counter,
                                log_table, log_threshold: int) -> None:
    """Compute -log(prob), phase-flip if <= threshold, uncompute."""
    neg_log_accumulate(qc, path_qubits, counter, log_table)
    threshold_phase_flip_below_or_equal(qc, counter, log_threshold)
    neg_log_accumulate_uncompute(qc, path_qubits, counter, log_table)


def build_weighted_grover(d: int, log_table, log_threshold: int,
                          n_counter: int, n_iterations: int) -> QuantumCircuit:
    path = QuantumRegister(d, name='path')
    counter = QuantumRegister(n_counter, name='count')
    qc = QuantumCircuit(path, counter)

    qc.h(path)

    for _ in range(n_iterations):
        weighted_structured_oracle(qc, path, counter, log_table, log_threshold)
        diffusion(qc, path)

    qc.measure_all()
    return qc


def compute_marked_paths_classical(d: int, log_table, log_threshold: int) -> set[int]:
    """Ground-truth: enumerate paths, compute -log sum, mark if <= threshold."""
    marked = set()
    for idx in range(2 ** d):
        total = 0
        for i in range(d):
            bit = (idx >> i) & 1
            total += log_table[i][bit]
        if total <= log_threshold:
            marked.add(idx)
    return marked


def optimal_iterations(d: int, n_marked: int) -> int:
    n_items = 2 ** d
    if n_marked == 0 or n_marked >= n_items:
        return 0
    theta = math.asin(math.sqrt(n_marked / n_items))
    return max(0, round((math.pi / (4 * theta)) - 0.5))


def run_weighted_test(d: int, log_table, log_threshold: int,
                       n_counter: int, shots: int = 4096) -> dict:
    marked = compute_marked_paths_classical(d, log_table, log_threshold)
    M = len(marked)
    k = optimal_iterations(d, M)
    qc = build_weighted_grover(d, log_table, log_threshold, n_counter, k)

    sim = AerSimulator()
    basis = ['h', 'x', 'z', 'cx', 'ccx', 's', 'sdg', 't', 'tdg', 'rz', 'sx']
    qc_t = transpile(qc, basis_gates=basis, optimization_level=1)
    counts = sim.run(qc_t, shots=shots).result().get_counts()

    uniform_expectation = shots / (2 ** d)
    threshold_count = max(1, int(1.5 * uniform_expectation))

    recovered = set()
    marked_shots = 0
    total_shots = 0
    for bitstring, count in counts.items():
        clean = bitstring.replace(' ', '')
        path_bits = clean[-d:]
        path_idx = int(path_bits, 2)
        total_shots += count
        if path_idx in marked:
            marked_shots += count
        if count >= threshold_count and path_idx in marked:
            recovered.add(path_idx)

    return {
        'd': d,
        'log_threshold': log_threshold,
        'M': M,
        'iterations': k,
        'recovered': len(recovered),
        'recall': len(recovered) / max(M, 1),
        'prob_marked': marked_shots / max(total_shots, 1),
        'gates_transpiled': sum(qc_t.count_ops().values()),
    }


def demo():
    """Realistic toy: attack tree depth d=4, per-depth (p_left, p_right).

    Test scenario: at each depth, 'left' = safe choice (high p), 'right' = risky.
    """
    print("\nWeighted structured oracle: real path-probability evaluation\n")

    # Test 1: simple case, p_L=0.5 (cost 1), p_R=0.125 (cost 3)
    print("Case 1: d=4, p_L=0.5 (-log=1), p_R=0.125 (-log=3) uniform")
    log_table = [(1, 3)] * 4
    n_counter = 4  # max sum = 4*3 = 12, fits in 4 bits
    for log_threshold in [4, 6, 8, 10]:
        r = run_weighted_test(4, log_table, log_threshold, n_counter)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_threshold}: M={r['M']:>2}, iter={r['iterations']}, "
              f"rec={r['recovered']:>2}/{r['M']:<2} ({r['recall']:.0%}), "
              f"P(mark)={r['prob_marked']:.2f}, gates={r['gates_transpiled']:>5}  [{status}]")

    # Test 2: varying per-depth probabilities
    print("\nCase 2: d=4, varying per-depth (early decisions riskier)")
    log_table = [(1, 4), (1, 3), (1, 2), (1, 1)]  # early right turns most costly
    n_counter = 4  # max = 4+3+2+1 = 10
    for log_threshold in [4, 6, 8]:
        r = run_weighted_test(4, log_table, log_threshold, n_counter)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_threshold}: M={r['M']:>2}, iter={r['iterations']}, "
              f"rec={r['recovered']:>2}/{r['M']:<2} ({r['recall']:.0%}), "
              f"P(mark)={r['prob_marked']:.2f}, gates={r['gates_transpiled']:>5}  [{status}]")

    # Test 3: d=5 with real EPSS-style values
    print("\nCase 3: d=5, EPSS-like quantized probabilities")
    real_probs = [(0.5, 0.05), (0.4, 0.02), (0.6, 0.1), (0.3, 0.001), (0.5, 0.01)]
    log_table_real = [(quantize_neg_log(pL, 15), quantize_neg_log(pR, 15))
                      for pL, pR in real_probs]
    print(f"  Quantized -log table: {log_table_real}")
    max_sum = sum(max(a, b) for a, b in log_table_real)
    n_counter = max(4, math.ceil(math.log2(max_sum + 1)))
    print(f"  Max counter value: {max_sum}, using {n_counter} counter qubits")
    for log_threshold in [10, 15, 20, 25]:
        r = run_weighted_test(5, log_table_real, log_threshold, n_counter)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_threshold}: M={r['M']:>2}, iter={r['iterations']}, "
              f"rec={r['recovered']:>2}/{r['M']:<2} ({r['recall']:.0%}), "
              f"P(mark)={r['prob_marked']:.2f}, gates={r['gates_transpiled']:>5}  [{status}]")


if __name__ == "__main__":
    demo()
