"""Qiskit Grover amplitude amplification for indexed path search.

Uses ONLY standard gates (H, X, MCX) — no Diagonal/UnitaryGate, since
those don't compile cleanly to AerSimulator in Qiskit 2.x.

Oracle pattern (phase-flip |idx>):
  1. Apply X to qubits where idx has a 0-bit  -> rotates |idx> to |11..1>
  2. Apply multi-controlled Z on all qubits   -> phase-flips |11..1>
  3. Apply X again to those same qubits       -> restores, leaves -1 phase

Multi-controlled Z is implemented as H(target) - MCX - H(target), since
Qiskit doesn't have a native multi-controlled Z gate in 2.x.

For M marked states, we apply this M times in series. Each pass is a
unitary that phase-flips exactly one specific basis state and leaves all
others unchanged, so the composition correctly phase-flips all M states.
"""
import math
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def _multi_controlled_z(qc: QuantumCircuit, n_qubits: int) -> None:
    """Phase-flip |11..1>. In-place modification of qc."""
    if n_qubits == 1:
        qc.z(0)
    elif n_qubits == 2:
        qc.cz(0, 1)
    else:
        qc.h(n_qubits - 1)
        qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
        qc.h(n_qubits - 1)


def _phase_flip_basis_state(qc: QuantumCircuit, idx: int, n_qubits: int) -> None:
    """Phase-flip |idx> using only X, H, MCX gates. In-place."""
    # Qiskit convention: qubit q corresponds to bit q of the integer (LSB at q=0).
    zero_qubits = [q for q in range(n_qubits) if not ((idx >> q) & 1)]
    for q in zero_qubits:
        qc.x(q)
    _multi_controlled_z(qc, n_qubits)
    for q in zero_qubits:
        qc.x(q)


def build_oracle(n_qubits: int, marked_indices: list[int]) -> QuantumCircuit:
    """Phase oracle: -|idx> for idx in marked_indices, +|j> otherwise."""
    qc = QuantumCircuit(n_qubits, name='oracle')
    for idx in marked_indices:
        _phase_flip_basis_state(qc, idx, n_qubits)
    return qc


def build_diffusion(n_qubits: int) -> QuantumCircuit:
    """Diffusion operator: 2|s><s| - I, where |s> is uniform superposition."""
    qc = QuantumCircuit(n_qubits, name='diffusion')
    qc.h(range(n_qubits))
    qc.x(range(n_qubits))
    _multi_controlled_z(qc, n_qubits)
    qc.x(range(n_qubits))
    qc.h(range(n_qubits))
    return qc


def build_grover_circuit(
    n_qubits: int,
    marked_indices: list[int],
    n_iterations: int,
) -> QuantumCircuit:
    """Full Grover circuit: H^n -> (oracle . diffusion)^k -> measure."""
    qc = QuantumCircuit(n_qubits)
    qc.h(range(n_qubits))

    oracle = build_oracle(n_qubits, marked_indices)
    diffusion = build_diffusion(n_qubits)

    for _ in range(n_iterations):
        qc.compose(oracle, inplace=True)
        qc.compose(diffusion, inplace=True)

    qc.measure_all()
    return qc


def optimal_iterations(n_items: int, n_marked: int) -> int:
    """Exact optimal k that maximizes sin^2((2k+1) * theta), theta = asin(sqrt(M/N)).

    Equivalent to k = round(pi/(4*theta) - 1/2). For M << N this reduces to
    the standard pi/4 * sqrt(N/M) approximation. For M close to N, returns 0
    (uniform-superposition measurement is already optimal).
    """
    if n_marked == 0 or n_marked >= n_items:
        return 0
    theta = math.asin(math.sqrt(n_marked / n_items))
    k_real = (math.pi / (4 * theta)) - 0.5
    return max(0, round(k_real))


def find_marked_paths_grover(
    all_paths: list[tuple[list[int], float]],
    threshold: float,
    shots: int = 2048,
) -> tuple[list[tuple[list[int], float]], int]:
    """Run Grover to find paths with cumulative probability >= threshold.

    Returns (found_paths, n_oracle_queries).
    """
    n = len(all_paths)
    if n == 0:
        return [], 0

    n_qubits = max(1, math.ceil(math.log2(max(n, 2))))
    n_padded = 2 ** n_qubits

    marked_indices = [i for i in range(n) if all_paths[i][1] >= threshold]
    if not marked_indices:
        return [], 0

    k = optimal_iterations(n_padded, len(marked_indices))
    # k=0 means uniform superposition is already optimal (high marked density).
    # Build circuit anyway with zero Grover iterations; just initial Hadamards + measure.
    qc = build_grover_circuit(n_qubits, marked_indices, k)

    sim = AerSimulator()
    # Transpile to Aer's basis gates explicitly to avoid 'unknown instruction'
    qc_t = transpile(qc, sim)
    result = sim.run(qc_t, shots=shots).result()
    counts = result.get_counts()

    # Filter measured states: an unmarked state's expected count under uniform
    # measurement is `shots / n_padded`. Mark a state as "found" if it's
    # measured noticeably above that — set the cutoff at 1.5x uniform expectation
    # so that even when M is large (and marked states share shots) we still
    # detect them above the unmarked-noise floor.
    uniform_expectation = shots / n_padded
    threshold_count = max(1, int(1.5 * uniform_expectation))
    found: set[int] = set()
    for bitstring, count in counts.items():
        if count < threshold_count:
            continue
        clean = bitstring.replace(' ', '')
        idx = int(clean, 2)
        if idx < n and all_paths[idx][1] >= threshold:
            found.add(idx)

    return [all_paths[i] for i in found], k
