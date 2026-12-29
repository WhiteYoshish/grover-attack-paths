"""Noisy quantum simulation: how does Grover degrade under realistic gate noise?

The honest research question this project has to answer before claiming
practical relevance: at what gate-error rate does Grover stop recovering
marked states reliably?

Uses Aer's NoiseModel with depolarizing errors on 1q and 2q gates and
readout flip errors, sweeping across error rates from 0 (noiseless) up to
~5% (much worse than current hardware).
"""
import math

from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError

from quantum import build_grover_circuit, optimal_iterations


def make_noise_model(
    p_1q: float = 0.001,
    p_2q: float = 0.01,
    p_readout: float = 0.02,
) -> NoiseModel:
    """Realistic-ish hardware noise model.

    Defaults roughly match current superconducting hardware (IBM Heron-class):
    - 1-qubit gate error ~ 1e-3
    - 2-qubit gate error ~ 1e-2
    - Readout error ~ 2e-2
    """
    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(
        depolarizing_error(p_1q, 1),
        ['h', 'x', 'z', 'sx', 's', 'sdg', 't', 'tdg', 'rz', 'ry', 'rx', 'u', 'u1', 'u2', 'u3'],
    )
    nm.add_all_qubit_quantum_error(
        depolarizing_error(p_2q, 2),
        ['cx', 'cz', 'cy', 'ecr', 'iswap'],
    )
    nm.add_all_qubit_readout_error(
        ReadoutError([[1 - p_readout, p_readout], [p_readout, 1 - p_readout]])
    )
    return nm


def run_grover_noisy(
    n_qubits: int,
    marked_indices: list[int],
    noise_model: NoiseModel | None,
    shots: int = 4096,
) -> dict[str, int]:
    n_padded = 2 ** n_qubits
    k = optimal_iterations(n_padded, len(marked_indices))
    qc = build_grover_circuit(n_qubits, marked_indices, k)
    sim = AerSimulator(noise_model=noise_model)
    qc_t = transpile(qc, sim)
    return sim.run(qc_t, shots=shots).result().get_counts()


def marked_state_probability(counts: dict[str, int], marked_indices: list[int]) -> float:
    """Fraction of shots that landed on a marked basis state."""
    marked_set = set(marked_indices)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    marked_hits = sum(
        c for bs, c in counts.items()
        if int(bs.replace(' ', ''), 2) in marked_set
    )
    return marked_hits / total


def noise_sweep(
    n_qubits: int,
    marked_indices: list[int],
    error_rates: list[float],
    shots: int = 4096,
) -> list[tuple[float, float]]:
    """For each error rate, run Grover and report P(marked state measured).

    Returns list of (1q_error_rate, prob_marked) tuples.
    By convention p_2q = 10 * p_1q, p_readout = 5 * p_1q (matches hardware ratios).
    """
    results = []
    for p in error_rates:
        if p == 0:
            nm = None
        else:
            nm = make_noise_model(p_1q=p, p_2q=min(p * 10, 0.5), p_readout=min(p * 5, 0.4))
        counts = run_grover_noisy(n_qubits, marked_indices, nm, shots=shots)
        prob = marked_state_probability(counts, marked_indices)
        results.append((p, prob))
        print(f"  p_1q={p:.4f}: P(marked) = {prob:.3f}")
    return results


if __name__ == "__main__":
    # Test problem: 5-qubit Grover (N=32, M=4)
    n_qubits = 5
    marked_indices = [3, 7, 11, 19]

    rates = [0, 0.0001, 0.0005, 0.001, 0.003, 0.005, 0.01, 0.02, 0.05]

    print(f"Noise sweep: n_qubits={n_qubits}, M={len(marked_indices)}, N={2**n_qubits}")
    print(f"Theoretical noiseless P(marked) = {math.sin((2*optimal_iterations(2**n_qubits, len(marked_indices))+1) * math.asin(math.sqrt(len(marked_indices)/2**n_qubits)))**2:.3f}")
    print()
    results = noise_sweep(n_qubits, marked_indices, rates)

    print("\nResults:")
    print(f"{'p_1q':<10} {'P(marked)':<12} {'recall vs noiseless':<20}")
    noiseless_p = results[0][1]
    for p, prob in results:
        recall = prob / noiseless_p if noiseless_p > 0 else 0
        print(f"{p:<10.4f} {prob:<12.3f} {recall:<20.2%}")
