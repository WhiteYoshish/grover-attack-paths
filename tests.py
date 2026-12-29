"""Correctness tests for the quantum attack graphs project.

Run: python tests.py

Verifies:
1. Attack graph generation produces valid DAGs with start->target reachability
2. Classical Dijkstra finds the same max-probability path as exhaustive search
3. optimal_iterations matches the exact theoretical formula
4. Grover oracle correctly phase-flips exactly the marked states (no others)
5. Grover finds all marked states with high probability on noiseless simulator
"""
import math

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from attack_graph import generate_attack_graph, enumerate_paths
from classical import best_path_dijkstra
from quantum import build_oracle, build_grover_circuit, optimal_iterations


def test_attack_graph_reachable():
    """Graph generator always produces a start->target path."""
    for seed in range(20):
        ag = generate_attack_graph(n_nodes=8, edge_density=0.4, seed=seed)
        assert nx.has_path(ag.graph, ag.start, ag.target), f"seed {seed}: no path"
    print("PASS test_attack_graph_reachable")


def test_dijkstra_matches_exhaustive():
    """Dijkstra-on-neg-log finds the same path as exhaustive enumeration."""
    for seed in [1, 7, 13, 42, 99]:
        ag = generate_attack_graph(n_nodes=8, edge_density=0.6, seed=seed)
        dj_path, dj_prob = best_path_dijkstra(ag)
        all_paths = enumerate_paths(ag, max_length=8)
        best_exhaustive = max(all_paths, key=lambda x: x[1])
        assert math.isclose(dj_prob, best_exhaustive[1], rel_tol=1e-9), \
            f"seed {seed}: dijkstra prob {dj_prob} != exhaustive {best_exhaustive[1]}"
    print("PASS test_dijkstra_matches_exhaustive")


def test_optimal_iterations_formula():
    """k_opt should maximize sin^2((2k+1)*theta) for theta = asin(sqrt(M/N))."""
    for n_items, n_marked in [(32, 4), (64, 12), (128, 8), (16, 1), (256, 64)]:
        k = optimal_iterations(n_items, n_marked)
        theta = math.asin(math.sqrt(n_marked / n_items))
        prob_k = math.sin((2 * k + 1) * theta) ** 2
        prob_k_minus_1 = math.sin((2 * max(k-1, 0) + 1) * theta) ** 2
        prob_k_plus_1 = math.sin((2 * (k+1) + 1) * theta) ** 2
        assert prob_k >= prob_k_minus_1 - 1e-9, \
            f"N={n_items} M={n_marked}: k={k} ({prob_k:.3f}) worse than k-1 ({prob_k_minus_1:.3f})"
        assert prob_k >= prob_k_plus_1 - 1e-9, \
            f"N={n_items} M={n_marked}: k={k} ({prob_k:.3f}) worse than k+1 ({prob_k_plus_1:.3f})"
    print("PASS test_optimal_iterations_formula")


def test_oracle_phase_flips_correctly():
    """Oracle should apply -1 phase to marked states and +1 to all others."""
    for n_qubits, marked in [(3, [0, 5]), (4, [3, 10]), (2, [1])]:
        oracle = build_oracle(n_qubits, marked)
        n_states = 2 ** n_qubits

        for state_idx in range(n_states):
            qc = QuantumCircuit(n_qubits)
            # Prepare basis state |state_idx>
            bits = format(state_idx, f'0{n_qubits}b')
            for q in range(n_qubits):
                if bits[n_qubits - 1 - q] == '1':
                    qc.x(q)
            qc.compose(oracle, inplace=True)

            sv = Statevector(qc)
            expected_sign = -1 if state_idx in marked else 1
            actual_amplitude = sv.data[state_idx]
            assert math.isclose(actual_amplitude.real, expected_sign, abs_tol=1e-9), \
                f"n={n_qubits} marked={marked} state={state_idx}: amplitude={actual_amplitude}, expected {expected_sign}"
    print("PASS test_oracle_phase_flips_correctly")


def test_grover_finds_marked_high_probability():
    """Full Grover circuit measures marked states with high probability."""
    cases = [
        (4, [3]),         # N=16, M=1: theoretical 96% (3 iterations)
        (5, [3, 7, 11, 19]),  # N=32, M=4
        (6, list(range(8))),  # N=64, M=8
    ]
    sim = AerSimulator()
    for n_qubits, marked in cases:
        n = 2 ** n_qubits
        k = optimal_iterations(n, len(marked))
        qc = build_grover_circuit(n_qubits, marked, k)
        qc_t = transpile(qc, sim)
        counts = sim.run(qc_t, shots=4096).result().get_counts()

        marked_set = set(marked)
        marked_shots = sum(c for bs, c in counts.items()
                          if int(bs.replace(' ', ''), 2) in marked_set)
        prob_marked = marked_shots / sum(counts.values())

        theta = math.asin(math.sqrt(len(marked) / n))
        theoretical = math.sin((2 * k + 1) * theta) ** 2

        assert prob_marked >= theoretical - 0.05, \
            f"n={n_qubits} M={len(marked)}: measured {prob_marked:.3f} vs theoretical {theoretical:.3f}"
    print("PASS test_grover_finds_marked_high_probability")


def test_structured_increment_decrement():
    """Counter increments and decrements are correct on small cases."""
    from structured import increment_controlled, decrement_controlled
    from qiskit import QuantumCircuit, QuantumRegister
    from qiskit.quantum_info import Statevector

    counter = QuantumRegister(3, 'c')
    ctrl = QuantumRegister(1, 'ctrl')
    qc = QuantumCircuit(counter, ctrl)
    # Set ctrl=1, counter=2 (010)
    qc.x(ctrl[0])
    qc.x(counter[1])
    increment_controlled(qc, counter, ctrl[0])
    sv = Statevector(qc)
    # Expect counter = 3 (011), ctrl = 1 → state |1 011> with 1 = ctrl (highest), counter[2..0] = 011
    expected_idx = 0b1011  # ctrl=1 (MSB after counter), counter = 3
    # Qiskit qubit order: first-added is LSB. Order is counter[0], counter[1], counter[2], ctrl[0].
    # State index = ctrl*8 + counter[2]*4 + counter[1]*2 + counter[0] = 1*8 + 0*4 + 1*2 + 1 = 11
    assert abs(sv.data[11]) > 0.99, f"increment failed, sv={sv.data}"

    # Now decrement back to 2
    decrement_controlled(qc, counter, ctrl[0])
    sv = Statevector(qc)
    # Expect counter = 2, ctrl = 1, state index = 1*8 + 0*4 + 1*2 + 0 = 10
    assert abs(sv.data[10]) > 0.99, f"decrement failed"
    print("PASS test_structured_increment_decrement")


def test_structured_grover_recall():
    """structured.py: Hamming-weight Grover recovers correct marked paths."""
    from structured import run_structured_grover
    r = run_structured_grover(d=6, k_threshold=5)
    assert r['recall'] >= 0.95, f"d=6 k>=5: recall={r['recall']}"
    assert r['n_marked_recovered'] == r['n_marked_theoretical']
    print("PASS test_structured_grover_recall")


def test_structured_weighted_recall():
    """structured_weighted.py: weighted log-prob oracle recovers correct paths."""
    from structured_weighted import run_weighted_test
    log_table = [(1, 3)] * 4
    r = run_weighted_test(4, log_table, log_threshold=6, n_counter=4)
    assert r['recall'] >= 0.9, f"weighted oracle recall={r['recall']}"
    print("PASS test_structured_weighted_recall")


def test_structured_graph_with_merge_points():
    """structured_graph.py: per-transition flag handles merge-point DAGs."""
    from structured_graph import make_3layer_dag, run_graph_test
    dag = make_3layer_dag()
    r = run_graph_test(dag, log_threshold=4, n_counter=4)
    assert r['recall'] >= 0.9, f"3-layer DAG merge test recall={r['recall']}"
    assert r['P_marked'] >= 0.85, f"P(marked) too low: {r['P_marked']}"
    print("PASS test_structured_graph_with_merge_points")


def test_structured_graph_four_layer():
    """structured_graph.py: scales to 4-layer DAG with merge points."""
    from structured_graph import make_4layer_dag, run_graph_test
    dag = make_4layer_dag()
    r = run_graph_test(dag, log_threshold=5, n_counter=4)
    assert r['recall'] >= 0.9, f"4-layer recall={r['recall']}"
    print("PASS test_structured_graph_four_layer")


if __name__ == "__main__":
    print("Running tests...")
    test_attack_graph_reachable()
    test_dijkstra_matches_exhaustive()
    test_optimal_iterations_formula()
    test_oracle_phase_flips_correctly()
    test_grover_finds_marked_high_probability()
    test_structured_increment_decrement()
    test_structured_grover_recall()
    test_structured_weighted_recall()
    test_structured_graph_with_merge_points()
    test_structured_graph_four_layer()
    print("\nAll tests passed.")
