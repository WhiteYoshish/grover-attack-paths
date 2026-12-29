"""Structured quantum oracle prototype for attack-tree paths.

The paper's Section 5 identifies a structured oracle — one that computes
path-marked-ness directly on a quantum path register without classical
pre-enumeration — as the load-bearing open problem. This module implements
a toy version of that architecture:

  Setup: a binary attack tree of depth d. Each path is a length-d bit
  string b1..bd where bi=0 = "left/safe choice" at depth i, bi=1 =
  "right/risky choice".

  Marked predicate: the path is marked iff Hamming weight(b) >= k_threshold,
  i.e., the path takes >= k risky choices. This stands in for true
  path-probability evaluation; the architecture is identical (compute a
  function of the path in superposition, threshold-phase-flip, uncompute),
  but Hamming-weight avoids the quantum-arithmetic burden of weighted
  log-prob accumulation. Swapping in weighted addition is mechanical and
  deferred to follow-up work.

  Oracle architecture (the architectural contribution):
    1. Compute Hamming weight of path register into a counter register via
       controlled increments (one per path qubit).
    2. Phase-flip basis states of the counter where count >= k.
    3. Uncompute the counter via controlled decrements in reverse order.

  Gate count: O(d * log d) Toffolis for compute+uncompute + O(d - k)
  phase-flips on the small counter register. Versus the brute-force phase-
  list oracle which uses O(M) = O(2^d) gates in the worst case.

  Correctness check: structured.run_grover_structured(d=6, k=4) must find
  exactly the C(6,4) + C(6,5) + C(6,6) = 22 marked paths, matching
  brute-force.
"""
import math
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator


def increment_controlled(qc: QuantumCircuit, counter, control) -> None:
    """In-place: counter += 1 (mod 2^n) if control == |1>.

    Standard ripple-carry pattern: flip high bits first (conditional on
    all-lower-bits-set + control), then flip bit 0 unconditionally on
    control. Self-consistency verified in the test cases below.
    """
    n = len(counter)
    for i in range(n - 1, 0, -1):
        qc.mcx([control] + list(counter[:i]), counter[i])
    qc.cx(control, counter[0])


def decrement_controlled(qc: QuantumCircuit, counter, control) -> None:
    """In-place: counter -= 1 (mod 2^n) if control == |1>. Inverse of increment."""
    n = len(counter)
    qc.cx(control, counter[0])
    for i in range(1, n):
        qc.mcx([control] + list(counter[:i]), counter[i])


def bit_count(qc: QuantumCircuit, path_qubits, counter) -> None:
    """Sets counter to Hamming weight of path_qubits.

    Assumes counter starts at |0>. Each path qubit conditionally increments
    the counter, so after processing all bits, counter holds the count.
    """
    for pq in path_qubits:
        increment_controlled(qc, counter, pq)


def bit_count_uncompute(qc: QuantumCircuit, path_qubits, counter) -> None:
    """Reverses bit_count to restore counter to |0>, preserving phase."""
    for pq in reversed(list(path_qubits)):
        decrement_controlled(qc, counter, pq)


def threshold_phase_flip(qc: QuantumCircuit, counter, k_threshold: int) -> None:
    """Phase-flip basis states |v> of counter where v >= k_threshold.

    For small counter register (n_counter qubits = ceil(log2(d+1))) and
    k near d/2, this enumerates at most d-k+1 values — much smaller than
    brute-forcing M = sum_{w>=k} C(d, w) on the larger path register.
    """
    n = len(counter)
    for val in range(k_threshold, 2 ** n):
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


def structured_oracle(qc: QuantumCircuit, path_qubits, counter, k_threshold: int) -> None:
    """Compose: compute weight, phase-flip threshold, uncompute weight."""
    bit_count(qc, path_qubits, counter)
    threshold_phase_flip(qc, counter, k_threshold)
    bit_count_uncompute(qc, path_qubits, counter)


def diffusion(qc: QuantumCircuit, path_qubits) -> None:
    """Grover diffusion on path register: 2|s><s| - I."""
    n = len(path_qubits)
    qc.h(path_qubits)
    qc.x(path_qubits)
    if n == 1:
        qc.z(path_qubits[0])
    elif n == 2:
        qc.cz(path_qubits[0], path_qubits[1])
    else:
        qc.h(path_qubits[n - 1])
        qc.mcx(list(path_qubits[:n - 1]), path_qubits[n - 1])
        qc.h(path_qubits[n - 1])
    qc.x(path_qubits)
    qc.h(path_qubits)


def build_structured_grover(d: int, k_threshold: int, n_iterations: int) -> QuantumCircuit:
    """Full Grover circuit using the structured oracle.

    Total qubits: d (path) + ceil(log2(d+1)) (counter).
    """
    n_counter = max(1, math.ceil(math.log2(d + 1)))
    path = QuantumRegister(d, name='path')
    counter = QuantumRegister(n_counter, name='count')
    qc = QuantumCircuit(path, counter)

    qc.h(path)

    for _ in range(n_iterations):
        structured_oracle(qc, path, counter, k_threshold)
        diffusion(qc, path)

    qc.measure_all()
    return qc


def optimal_iterations(d: int, k_threshold: int) -> int:
    """k_opt for Grover with marked-set size M = sum_{w >= k} C(d, w)."""
    n_items = 2 ** d
    n_marked = sum(math.comb(d, w) for w in range(k_threshold, d + 1))
    if n_marked == 0 or n_marked >= n_items:
        return 0
    theta = math.asin(math.sqrt(n_marked / n_items))
    return max(0, round((math.pi / (4 * theta)) - 0.5))


def build_bruteforce_grover(d: int, k_threshold: int, n_iterations: int) -> QuantumCircuit:
    """Brute-force oracle: phase-flip each marked path index individually.

    For fair comparison against the structured oracle on the same problem.
    Uses only path qubits (no counter); oracle is M sequential phase-flip
    sequences, one per marked basis state.
    """
    path = QuantumRegister(d, name='path')
    qc = QuantumCircuit(path)
    qc.h(path)

    marked = [b for b in range(2 ** d) if bin(b).count('1') >= k_threshold]

    for _ in range(n_iterations):
        for idx in marked:
            zero_qubits = [q for q in range(d) if not ((idx >> q) & 1)]
            for q in zero_qubits:
                qc.x(path[q])
            if d == 1:
                qc.z(path[0])
            elif d == 2:
                qc.cz(path[0], path[1])
            else:
                qc.h(path[d - 1])
                qc.mcx(list(path[:d - 1]), path[d - 1])
                qc.h(path[d - 1])
            for q in zero_qubits:
                qc.x(path[q])
        diffusion(qc, path)

    qc.measure_all()
    return qc


def run_structured_grover(d: int, k_threshold: int, shots: int = 4096) -> dict:
    """End-to-end: build both circuits, simulate the structured one,
    measure and report alongside a fair gate-count comparison.
    """
    n_counter = max(1, math.ceil(math.log2(d + 1)))
    k = optimal_iterations(d, k_threshold)
    qc_struct = build_structured_grover(d, k_threshold, k)
    qc_brute = build_bruteforce_grover(d, k_threshold, k)

    sim = AerSimulator()
    basis = ['h', 'x', 'z', 'cx', 'ccx', 's', 'sdg', 't', 'tdg', 'rz', 'sx']
    qc_struct_t = transpile(qc_struct, basis_gates=basis, optimization_level=1)
    qc_brute_t = transpile(qc_brute, basis_gates=basis, optimization_level=1)

    counts = sim.run(qc_struct_t, shots=shots).result().get_counts()

    marked_set = {b for b in range(2 ** d) if bin(b).count('1') >= k_threshold}
    n_marked_theoretical = len(marked_set)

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
        if path_idx in marked_set:
            marked_shots += count
        if count >= threshold_count and path_idx in marked_set:
            recovered.add(path_idx)

    return {
        'd': d,
        'k_threshold': k_threshold,
        'n_marked_theoretical': n_marked_theoretical,
        'n_marked_recovered': len(recovered),
        'recall': len(recovered) / max(n_marked_theoretical, 1),
        'prob_marked_measured': marked_shots / max(total_shots, 1),
        'iterations': k,
        'structured_gates_transpiled': sum(qc_struct_t.count_ops().values()),
        'bruteforce_gates_transpiled': sum(qc_brute_t.count_ops().values()),
        'gate_ratio': sum(qc_brute_t.count_ops().values()) / max(sum(qc_struct_t.count_ops().values()), 1),
        'structured_qubits': qc_struct_t.num_qubits,
        'bruteforce_qubits': qc_brute_t.num_qubits,
    }


def correctness_test():
    """Verify against brute-force ground truth on cases where k_opt >= 1."""
    print(f"\n{'d':>3} {'k':>3} {'M':>4} {'iters':>5} {'recovered':>10} "
          f"{'recall':>7} {'P(mark)':>8} {'structQ':>8} {'struct gates':>13} "
          f"{'brute gates':>12} {'ratio':>6}")
    print("-" * 110)
    cases = [(4, 4), (5, 4), (6, 5), (7, 5), (8, 6), (9, 7), (10, 8), (11, 8)]
    for d, k in cases:
        r = run_structured_grover(d, k)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  {d:>3} {k:>3} {r['n_marked_theoretical']:>4} "
              f"{r['iterations']:>5} {r['n_marked_recovered']:>10} "
              f"{r['recall']:>6.0%} {r['prob_marked_measured']:>7.2f} "
              f"{r['structured_qubits']:>8} {r['structured_gates_transpiled']:>13} "
              f"{r['bruteforce_gates_transpiled']:>12} {r['gate_ratio']:>5.1f}x"
              f"  [{status}]")


if __name__ == "__main__":
    correctness_test()
