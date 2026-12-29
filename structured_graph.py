"""Structured oracle on a layered DAG (with merge points handled correctly).

Closes paper.md Section 5.3 step 3. Extends the structured oracle architecture
from binary trees (where path-bit meanings are independent) to arbitrary
layered DAGs (where each choice's meaning depends on the current vertex).

Architecture: per-transition flag ancillas.

  - For each forward transition T_i = (v_i, c_i, next_v_i, log_p_i), we
    allocate a flag qubit a_i.
  - Forward pass: in order, for each T_i:
      1. Compute a_i = (position == v_i AND path_bit_layer == c_i)
      2. Conditional position update (XOR flip_bits controlled by a_i)
      3. Conditional counter increment (controlled by a_i)
  - Flags persist through the whole forward pass.
  - Phase-flip on (position == target AND counter <= threshold).
  - Reverse pass: in STRICT REVERSE ORDER:
      1. Undo position update (CX(a_i, position[bit]) for flip bits)
      2. Undo counter (decrement controlled by a_i)
      3. Uncompute a_i (re-apply the compute since position is now back
         to its pre-T_i state)

  This handles merge points correctly because each transition's flag is
  preserved and only that flag controls the corresponding inverse update.

  Cost: one ancilla per transition. For a typical layered DAG with d
  layers and t transitions per layer, total ancillas = d*t.
"""
import math
from dataclasses import dataclass, field
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit_aer import AerSimulator

from structured import increment_controlled, decrement_controlled, diffusion


@dataclass
class LayeredDAG:
    n_vertices: int
    start: int
    target: int
    transitions: list[list[tuple[int, int, int, int]]] = field(default_factory=list)

    @property
    def n_layers(self) -> int:
        return len(self.transitions)

    @property
    def n_path_bits(self) -> int:
        return self.n_layers

    @property
    def n_transitions_total(self) -> int:
        return sum(len(t) for t in self.transitions)


def _compute_flag(qc, position, path_bit, flag, v, c, n_p):
    """Compute flag = (position == v AND path_bit == c). Assumes flag starts at |0>."""
    zero_pos = [i for i in range(n_p) if not ((v >> i) & 1)]
    for q in zero_pos:
        qc.x(position[q])
    if c == 0:
        qc.x(path_bit)
    qc.mcx(list(position) + [path_bit], flag)
    for q in zero_pos:
        qc.x(position[q])
    if c == 0:
        qc.x(path_bit)


def _apply_update(qc, position, counter, flag, v, next_v, log_p, n_p):
    """Apply position XOR flip_bits and counter += log_p, controlled by flag."""
    flip_bits = v ^ next_v
    for bit_i in range(n_p):
        if (flip_bits >> bit_i) & 1:
            qc.cx(flag, position[bit_i])
    for _ in range(log_p):
        increment_controlled(qc, counter, flag)


def _undo_update(qc, position, counter, flag, v, next_v, log_p, n_p):
    """Inverse of _apply_update."""
    for _ in range(log_p):
        decrement_controlled(qc, counter, flag)
    flip_bits = v ^ next_v
    for bit_i in range(n_p):
        if (flip_bits >> bit_i) & 1:
            qc.cx(flag, position[bit_i])


def graph_forward(qc, position, path_bits, counter, flags, dag, n_p):
    """Forward pass with per-transition flags. flags must be a list of QuantumRegister
    bits with one element per transition (in flat order)."""
    flag_idx = 0
    for layer_idx, layer_trans in enumerate(dag.transitions):
        pb = path_bits[layer_idx]
        for v, c, next_v, log_p in layer_trans:
            flag = flags[flag_idx]
            _compute_flag(qc, position, pb, flag, v, c, n_p)
            _apply_update(qc, position, counter, flag, v, next_v, log_p, n_p)
            flag_idx += 1


def graph_reverse(qc, position, path_bits, counter, flags, dag, n_p):
    """Reverse pass: undo updates then uncompute flags, in strict reverse order."""
    flag_idx = sum(len(layer) for layer in dag.transitions) - 1
    for layer_idx in reversed(range(len(dag.transitions))):
        pb = path_bits[layer_idx]
        for v, c, next_v, log_p in reversed(dag.transitions[layer_idx]):
            flag = flags[flag_idx]
            _undo_update(qc, position, counter, flag, v, next_v, log_p, n_p)
            # After undo, position is back to v. Uncompute flag using v.
            _compute_flag(qc, position, pb, flag, v, c, n_p)
            flag_idx -= 1


def initialize_position(qc, position, start, n_p):
    for i in range(n_p):
        if (start >> i) & 1:
            qc.x(position[i])


def deinitialize_position(qc, position, start, n_p):
    initialize_position(qc, position, start, n_p)  # X is self-inverse


def phase_flip_target_low_counter(qc, position, counter, target, log_threshold, n_p, n_c):
    """Phase-flip basis states where position == target AND counter <= log_threshold."""
    zero_pos = [i for i in range(n_p) if not ((target >> i) & 1)]
    for q in zero_pos:
        qc.x(position[q])

    for val in range(0, min(log_threshold + 1, 2 ** n_c)):
        zero_count = [i for i in range(n_c) if not ((val >> i) & 1)]
        for q in zero_count:
            qc.x(counter[q])
        all_qubits = list(position) + list(counter)
        qc.h(all_qubits[-1])
        qc.mcx(all_qubits[:-1], all_qubits[-1])
        qc.h(all_qubits[-1])
        for q in zero_count:
            qc.x(counter[q])

    for q in zero_pos:
        qc.x(position[q])


def build_graph_grover(dag: LayeredDAG, log_threshold: int, n_counter: int,
                        n_iterations: int) -> QuantumCircuit:
    n_p = max(1, math.ceil(math.log2(dag.n_vertices + 1)))
    n_path = dag.n_path_bits
    n_trans = dag.n_transitions_total

    position = QuantumRegister(n_p, name='pos')
    path = QuantumRegister(n_path, name='path')
    counter = QuantumRegister(n_counter, name='count')
    flags = QuantumRegister(n_trans, name='flag')
    qc = QuantumCircuit(position, path, counter, flags)

    initialize_position(qc, position, dag.start, n_p)
    qc.h(path)

    for _ in range(n_iterations):
        graph_forward(qc, position, path, counter, list(flags), dag, n_p)
        phase_flip_target_low_counter(qc, position, counter, dag.target,
                                       log_threshold, n_p, n_counter)
        graph_reverse(qc, position, path, counter, list(flags), dag, n_p)
        diffusion(qc, path)

    qc.measure_all()
    return qc


def enumerate_paths_classical(dag, log_threshold):
    marked = set()
    for path_idx in range(2 ** dag.n_path_bits):
        position = dag.start
        log_sum = 0
        valid = True
        for layer_idx in range(dag.n_layers):
            bit = (path_idx >> layer_idx) & 1
            found = False
            for v, c, next_v, log_p in dag.transitions[layer_idx]:
                if v == position and c == bit:
                    position = next_v
                    log_sum += log_p
                    found = True
                    break
            if not found:
                valid = False
                break
        if valid and position == dag.target and log_sum <= log_threshold:
            marked.add(path_idx)
    return marked


def optimal_iterations(n_path_bits, n_marked):
    n_items = 2 ** n_path_bits
    if n_marked == 0 or n_marked >= n_items:
        return 0
    theta = math.asin(math.sqrt(n_marked / n_items))
    return max(0, round((math.pi / (4 * theta)) - 0.5))


def run_graph_test(dag, log_threshold, n_counter, shots=4096, method='auto'):
    marked = enumerate_paths_classical(dag, log_threshold)
    M = len(marked)
    k = optimal_iterations(dag.n_path_bits, M)
    qc = build_graph_grover(dag, log_threshold, n_counter, k)

    # Pick simulator method based on qubit count.
    # Above ~28 qubits, dense statevector becomes memory-bound; switch to MPS.
    if method == 'auto':
        method = 'matrix_product_state' if qc.num_qubits > 28 else 'statevector'

    sim = AerSimulator(method=method)
    basis = ['h', 'x', 'z', 'cx', 'ccx', 's', 'sdg', 't', 'tdg', 'rz', 'sx']
    qc_t = transpile(qc, basis_gates=basis, optimization_level=1)
    counts = sim.run(qc_t, shots=shots).result().get_counts()

    n_p = max(1, math.ceil(math.log2(dag.n_vertices + 1)))
    L = dag.n_path_bits

    uniform = shots / (2 ** L)
    threshold_count = max(1, int(1.5 * uniform))

    recovered = set()
    marked_shots = 0
    total = 0
    for bitstring, count in counts.items():
        clean = bitstring.replace(' ', '')
        # Layout order: position, path, counter, flags
        # In bitstring (LSB rightmost): position[0..n_p-1] = chars [-1..-n_p],
        # path[0..L-1] = chars [-(n_p+1)..-(n_p+L)]
        # Extract path bits: chars [-(n_p+L) : -n_p]
        path_chars = clean[-(n_p + L):-n_p]
        path_idx = int(path_chars, 2)
        total += count
        if path_idx in marked:
            marked_shots += count
        if count >= threshold_count and path_idx in marked:
            recovered.add(path_idx)

    return {
        'n_vertices': dag.n_vertices,
        'L': L,
        'log_threshold': log_threshold,
        'M': M,
        'M_recovered': len(recovered),
        'recall': len(recovered) / max(M, 1),
        'P_marked': marked_shots / max(total, 1),
        'iterations': k,
        'gates': sum(qc_t.count_ops().values()),
        'qubits': qc.num_qubits,
    }


def make_toy_dag():
    return LayeredDAG(
        n_vertices=5, start=0, target=3,
        transitions=[
            [(0, 0, 1, 1), (0, 1, 2, 1)],
            [(1, 0, 3, 1), (1, 1, 4, 2),
             (2, 0, 3, 1), (2, 1, 4, 1)],
        ],
    )


def make_3layer_dag():
    return LayeredDAG(
        n_vertices=7, start=0, target=5,
        transitions=[
            [(0, 0, 1, 1), (0, 1, 2, 2)],
            [(1, 0, 3, 1), (1, 1, 4, 2),
             (2, 0, 3, 2), (2, 1, 4, 1)],
            [(3, 0, 5, 1), (3, 1, 6, 2),
             (4, 0, 5, 2), (4, 1, 6, 1)],
        ],
    )


def make_4layer_dag():
    """4-layer DAG with merge points at every layer. 9 vertices, 12 transitions.

    Topology:
        0 -> {1, 2}      (layer 0)
        {1, 2} -> {3, 4}     (layer 1) — both 1 and 2 transition to both 3 and 4
        {3, 4} -> {5, 6}     (layer 2)
        {5, 6} -> 7 (target)  (layer 3)
    """
    return LayeredDAG(
        n_vertices=8, start=0, target=7,
        transitions=[
            [(0, 0, 1, 1), (0, 1, 2, 2)],
            [(1, 0, 3, 1), (1, 1, 4, 2),
             (2, 0, 3, 2), (2, 1, 4, 1)],
            [(3, 0, 5, 1), (3, 1, 6, 2),
             (4, 0, 5, 2), (4, 1, 6, 1)],
            [(5, 0, 7, 1), (5, 1, 7, 3),
             (6, 0, 7, 2), (6, 1, 7, 1)],
        ],
    )


def make_5layer_dag():
    """5-layer DAG with merge points throughout. 11 vertices, 18 transitions."""
    return LayeredDAG(
        n_vertices=11, start=0, target=9,
        transitions=[
            [(0, 0, 1, 1), (0, 1, 2, 2)],
            [(1, 0, 3, 1), (1, 1, 4, 2),
             (2, 0, 3, 2), (2, 1, 4, 1)],
            [(3, 0, 5, 1), (3, 1, 6, 2),
             (4, 0, 5, 2), (4, 1, 6, 1)],
            [(5, 0, 7, 1), (5, 1, 8, 2),
             (6, 0, 7, 2), (6, 1, 8, 1)],
            [(7, 0, 9, 1), (7, 1, 10, 2),
             (8, 0, 9, 2), (8, 1, 10, 1)],
        ],
    )


def make_6layer_dag():
    """6-layer DAG. 13 vertices, 22 transitions. ~36 qubits."""
    return LayeredDAG(
        n_vertices=13, start=0, target=11,
        transitions=[
            [(0, 0, 1, 1), (0, 1, 2, 2)],
            [(1, 0, 3, 1), (1, 1, 4, 2),
             (2, 0, 3, 2), (2, 1, 4, 1)],
            [(3, 0, 5, 1), (3, 1, 6, 2),
             (4, 0, 5, 2), (4, 1, 6, 1)],
            [(5, 0, 7, 1), (5, 1, 8, 2),
             (6, 0, 7, 2), (6, 1, 8, 1)],
            [(7, 0, 9, 1), (7, 1, 10, 2),
             (8, 0, 9, 2), (8, 1, 10, 1)],
            [(9, 0, 11, 1), (9, 1, 12, 2),
             (10, 0, 11, 2), (10, 1, 12, 1)],
        ],
    )


def make_7layer_dag():
    """7-layer DAG. 15 vertices, 26 transitions. ~42 qubits, hard MPS test."""
    return LayeredDAG(
        n_vertices=15, start=0, target=13,
        transitions=[
            [(0, 0, 1, 1), (0, 1, 2, 2)],
            [(1, 0, 3, 1), (1, 1, 4, 2),
             (2, 0, 3, 2), (2, 1, 4, 1)],
            [(3, 0, 5, 1), (3, 1, 6, 2),
             (4, 0, 5, 2), (4, 1, 6, 1)],
            [(5, 0, 7, 1), (5, 1, 8, 2),
             (6, 0, 7, 2), (6, 1, 8, 1)],
            [(7, 0, 9, 1), (7, 1, 10, 2),
             (8, 0, 9, 2), (8, 1, 10, 1)],
            [(9, 0, 11, 1), (9, 1, 12, 2),
             (10, 0, 11, 2), (10, 1, 12, 1)],
            [(11, 0, 13, 1), (11, 1, 14, 2),
             (12, 0, 13, 2), (12, 1, 14, 1)],
        ],
    )


def demo():
    print("\nStructured oracle on layered DAG with per-transition flags\n")

    dag = make_toy_dag()
    print(f"2-layer DAG (5 vertices, target = {dag.target})")
    for log_thr in [2, 3, 4]:
        r = run_graph_test(dag, log_thr, n_counter=3)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_thr}: M={r['M']}, iter={r['iterations']}, "
              f"rec={r['M_recovered']}/{r['M']} ({r['recall']:.0%}), "
              f"P(mark)={r['P_marked']:.2f}, gates={r['gates']}, "
              f"qubits={r['qubits']}  [{status}]")

    print(f"\n3-layer DAG (7 vertices, target = 5)")
    dag3 = make_3layer_dag()
    for log_thr in [3, 4, 5]:
        r = run_graph_test(dag3, log_thr, n_counter=4)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_thr}: M={r['M']}, iter={r['iterations']}, "
              f"rec={r['M_recovered']}/{r['M']} ({r['recall']:.0%}), "
              f"P(mark)={r['P_marked']:.2f}, gates={r['gates']}, "
              f"qubits={r['qubits']}  [{status}]")

    print(f"\n4-layer DAG (8 vertices, target = 7, all layers have merge points)")
    dag4 = make_4layer_dag()
    for log_thr in [4, 5, 6, 7]:
        r = run_graph_test(dag4, log_thr, n_counter=4)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_thr}: M={r['M']}, iter={r['iterations']}, "
              f"rec={r['M_recovered']}/{r['M']} ({r['recall']:.0%}), "
              f"P(mark)={r['P_marked']:.2f}, gates={r['gates']}, "
              f"qubits={r['qubits']}  [{status}]")

    print(f"\n5-layer DAG (11 vertices, target = 9)")
    dag5 = make_5layer_dag()
    for log_thr in [5, 6, 7]:
        r = run_graph_test(dag5, log_thr, n_counter=4)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr={log_thr}: M={r['M']}, iter={r['iterations']}, "
              f"rec={r['M_recovered']}/{r['M']} ({r['recall']:.0%}), "
              f"P(mark)={r['P_marked']:.2f}, gates={r['gates']}, "
              f"qubits={r['qubits']}  [{status}]")

    print(f"\n6-layer DAG (13 vertices, target = 11, MPS only — feasibility test)")
    dag6 = make_6layer_dag()
    try:
        r = run_graph_test(dag6, log_threshold=6, n_counter=4, shots=1024)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr=6: M={r['M']}, iter={r['iterations']}, "
              f"rec={r['M_recovered']}/{r['M']} ({r['recall']:.0%}), "
              f"P(mark)={r['P_marked']:.2f}, gates={r['gates']}, "
              f"qubits={r['qubits']}  [{status}]")
    except Exception as e:
        print(f"  FAILED with: {type(e).__name__}: {e}")

    print(f"\n7-layer DAG (15 vertices, target = 13, ~42 qubits — MPS ceiling test)")
    dag7 = make_7layer_dag()
    try:
        r = run_graph_test(dag7, log_threshold=7, n_counter=4, shots=1024)
        status = "OK" if (r['iterations'] == 0 or r['recall'] >= 0.9) else "FAIL"
        print(f"  log_thr=7: M={r['M']}, iter={r['iterations']}, "
              f"rec={r['M_recovered']}/{r['M']} ({r['recall']:.0%}), "
              f"P(mark)={r['P_marked']:.2f}, gates={r['gates']}, "
              f"qubits={r['qubits']}  [{status}]")
    except Exception as e:
        print(f"  FAILED with: {type(e).__name__}: {str(e)[:200]}")
        print(f"  This is informative — characterizes the simulator ceiling for")
        print(f"  this architecture at the current entanglement bond dimension.")


if __name__ == "__main__":
    demo()
