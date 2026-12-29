"""Visualizations: attack graph structure, path probability distribution, speedup curve.

Run:
    python visualize.py                          # saves to figure.png
    python visualize.py custom_path.png          # saves to custom path
"""
import math
import sys

import matplotlib.pyplot as plt
import networkx as nx

from attack_graph import generate_attack_graph, enumerate_paths
from quantum import optimal_iterations
from noisy import noise_sweep


def plot_attack_graph(ag, threshold=0.01, max_length=6, ax=None):
    """Render attack graph with marked paths highlighted."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 7))

    G = ag.graph
    # Layered left-to-right layout: x = node index (privilege level), y = jitter
    n = G.number_of_nodes()
    pos = {}
    import numpy as np
    rng = np.random.default_rng(7)
    for node in G.nodes():
        y_jitter = rng.uniform(-0.5, 0.5)
        pos[node] = (node, y_jitter)

    all_paths = enumerate_paths(ag, max_length=max_length)
    marked_paths = [p for p, prob in all_paths if prob >= threshold]

    edges_in_marked = set()
    for path in marked_paths:
        for u, v in zip(path[:-1], path[1:]):
            edges_in_marked.add((u, v))

    node_colors = []
    for n in G.nodes():
        if n == ag.start:
            node_colors.append('#2ecc71')  # green = foothold
        elif n == ag.target:
            node_colors.append('#e74c3c')  # red = compromise target
        else:
            node_colors.append('#bdc3c7')  # gray = intermediate

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=700,
                           edgecolors='black', linewidths=1.5, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=11, font_weight='bold', ax=ax)

    marked_edges = [(u, v) for u, v in G.edges() if (u, v) in edges_in_marked]
    other_edges = [(u, v) for u, v in G.edges() if (u, v) not in edges_in_marked]

    nx.draw_networkx_edges(G, pos, edgelist=other_edges, edge_color='#bdc3c7',
                           alpha=0.5, width=1, arrows=True, arrowsize=12,
                           connectionstyle='arc3,rad=0.1', ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=marked_edges, edge_color='#c0392b',
                           width=2.5, arrows=True, arrowsize=15,
                           connectionstyle='arc3,rad=0.1', ax=ax)

    edge_labels = {(u, v): f"{G[u][v]['probability']:.2f}" for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=7,
                                 bbox=dict(boxstyle='round,pad=0.2',
                                           facecolor='white', edgecolor='none', alpha=0.7),
                                 ax=ax)

    ax.set_title(f"Attack graph: {ag.n_nodes} nodes, {ag.n_edges} edges\n"
                 f"Green = foothold, red = target, crimson edges = on a marked path\n"
                 f"{len(marked_paths)} marked / {len(all_paths)} total simple paths "
                 f"(threshold = {threshold})",
                 fontsize=10)
    ax.axis('off')


def plot_probability_distribution(ag, threshold=0.01, max_length=6, ax=None):
    """Histogram of path probabilities with threshold marked."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 5))

    all_paths = enumerate_paths(ag, max_length=max_length)
    probs = [p for _, p in all_paths]
    n_marked = sum(1 for p in probs if p >= threshold)

    ax.hist(probs, bins=25, color='#3498db', edgecolor='black', alpha=0.75)
    ax.axvline(threshold, color='#c0392b', linestyle='--', linewidth=2,
               label=f'Threshold = {threshold}')
    ax.set_xscale('log')
    ax.set_xlabel('Cumulative path probability  P(attacker succeeds)', fontsize=10)
    ax.set_ylabel('Number of paths', fontsize=10)
    ax.set_title(f"Path probability distribution\n"
                 f"{n_marked} of {len(probs)} paths above threshold "
                 f"(M/N = {n_marked/max(len(probs),1):.2f})",
                 fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_speedup_curve(sizes, threshold=0.01, seed=42, ax=None, csv_path='results.csv'):
    """Classical vs quantum speedup across graph sizes.

    Reads both results.csv (synthetic) and results_epss.csv (real EPSS) if both
    exist, overlays the comparison. Otherwise falls back to single-seed estimates.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    import csv
    import statistics
    from collections import defaultdict
    from pathlib import Path

    def load_speedups(*paths):
        by_size = defaultdict(list)
        for path in paths:
            if not Path(path).exists():
                continue
            with open(path) as f:
                for row in csv.DictReader(f):
                    by_size[int(row['n_nodes'])].append(float(row['query_speedup']))
        return by_size

    csv_synthetic = Path(csv_path)
    csv_synthetic_large = Path('results_large.csv')
    csv_epss = Path('results_epss.csv')
    csv_epss_large = Path('results_large_epss.csv')

    synth = load_speedups(csv_synthetic, csv_synthetic_large)
    if synth:
        sizes_s = sorted(synth.keys())
        means_s = [statistics.mean(synth[n]) for n in sizes_s]
        stds_s = [statistics.stdev(synth[n]) if len(synth[n]) > 1 else 0 for n in sizes_s]
        ax.errorbar(sizes_s, means_s, yerr=stds_s, fmt='o-', color='#3498db',
                    linewidth=2, markersize=9, capsize=5,
                    label='Synthetic Beta(2,5) edges')
        for x, m in zip(sizes_s, means_s):
            ax.annotate(f"{m:.0f}x", xy=(x, m), textcoords='offset points',
                        xytext=(8, 8), fontsize=9, color='#3498db', weight='bold')

    epss = load_speedups(csv_epss, csv_epss_large)
    if epss:
        sizes_e = sorted(epss.keys())
        means_e = [statistics.mean(epss[n]) for n in sizes_e]
        stds_e = [statistics.stdev(epss[n]) if len(epss[n]) > 1 else 0 for n in sizes_e]
        ax.errorbar(sizes_e, means_e, yerr=stds_e, fmt='s-', color='#27ae60',
                    linewidth=2, markersize=9, capsize=5,
                    label='Real EPSS edges (FIRST.org, 11k pool)')
        for x, m in zip(sizes_e, means_e):
            ax.annotate(f"{m:.0f}x", xy=(x, m), textcoords='offset points',
                        xytext=(8, -16), fontsize=9, color='#27ae60', weight='bold')

    if synth or epss:
        ax.set_title(f"Quantum query-complexity speedup vs classical brute force\n"
                     f"(threshold = {threshold}, mean ± std across 8 to 15 seeds per size)",
                     fontsize=11)
        ax.set_yscale('log')
        ax.set_xlabel('Number of nodes in attack graph', fontsize=11)
        ax.set_ylabel('Speedup (classical queries / quantum queries)', fontsize=11)
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3, which='both')
        return

    if False:
        # Fall back to single-seed if no CSV
        classical_q, quantum_q, annotations = [], [], []
        for n in sizes:
            ag = generate_attack_graph(n_nodes=n, edge_density=0.7, seed=seed)
            all_paths = enumerate_paths(ag, max_length=6)
            n_padded = 2 ** max(1, math.ceil(math.log2(max(len(all_paths), 2))))
            n_marked = sum(1 for _, p in all_paths if p >= threshold)
            q = optimal_iterations(n_padded, n_marked) if n_marked else 0
            classical_q.append(len(all_paths))
            quantum_q.append(max(q, 1))
            annotations.append(f"M={n_marked}/N={len(all_paths)}")

        ax.plot(sizes, classical_q, 'o-', color='#3498db', linewidth=2,
                markersize=9, label='Classical brute force (single seed)')
        ax.plot(sizes, quantum_q, 's-', color='#c0392b', linewidth=2,
                markersize=9, label='Quantum Grover (single seed)')
        ax.set_title(f"Quantum query advantage (single seed {seed}, threshold = {threshold})",
                     fontsize=11)

    ax.set_xlabel('Number of nodes in attack graph', fontsize=11)
    ax.set_ylabel('Oracle queries (log scale)', fontsize=11)
    ax.set_yscale('log')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3, which='both')


def plot_noise_degradation(ax=None):
    """Recall vs gate error rate. Shows where the algorithm breaks."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    n_qubits = 5
    marked_indices = [3, 7, 11, 19]
    error_rates = [1e-5, 1e-4, 3e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2]

    print("Running noise sweep for visualization (this takes ~30s)...")
    results = noise_sweep(n_qubits, marked_indices, error_rates, shots=4096)
    rates = [r[0] for r in results]
    probs = [r[1] for r in results]

    theoretical_noiseless = math.sin(
        (2 * optimal_iterations(2 ** n_qubits, len(marked_indices)) + 1)
        * math.asin(math.sqrt(len(marked_indices) / 2 ** n_qubits))
    ) ** 2
    classical_random = len(marked_indices) / 2 ** n_qubits

    ax.semilogx(rates, probs, 'o-', color='#c0392b', linewidth=2, markersize=9,
                label='Grover (noisy)')
    ax.axhline(theoretical_noiseless, color='#2ecc71', linestyle='--', linewidth=2,
               label=f'Noiseless theoretical ({theoretical_noiseless:.2f})')
    ax.axhline(classical_random, color='#7f8c8d', linestyle=':', linewidth=2,
               label=f'Random sampling baseline ({classical_random:.2f})')

    # Mark current hardware regime
    ax.axvspan(3e-4, 1e-3, alpha=0.15, color='orange',
               label='Current IBM hardware\n(p_1q ~ 4e-4)')

    ax.set_xlabel('Single-qubit gate error rate (p_1q)', fontsize=11)
    ax.set_ylabel('P(measure marked state)', fontsize=11)
    ax.set_title("Grover degradation under realistic noise\n"
                 "(n_qubits=5, M=4, p_2q = 10*p_1q, p_readout = 5*p_1q)",
                 fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_ylim(0, 1.05)


def _decode_bitarray(meas_value):
    """Decode IBM Quantum BitArray JSON value into (counts, num_bits)."""
    import base64, zlib, io
    import numpy as np
    from collections import Counter

    arr_b64 = meas_value['array']['__value__']
    raw = base64.b64decode(arr_b64)
    arr = np.load(io.BytesIO(zlib.decompress(raw)))
    num_bits = meas_value['num_bits']

    counts = Counter()
    for shot in arr:
        val = 0
        for i, b in enumerate(shot):
            val |= int(b) << (8 * i)
        val &= (1 << num_bits) - 1
        counts[val] += 1
    return dict(counts), num_bits


def plot_hardware_calibration(ax=None):
    """Scatter measured P vs ECR gates with multiplicative noise model line.

    Visualizes the iter-25 finding that the multiplicative gate-error model
    (p_2q = 0.0035 calibrated from iter-22) holds at 39 ECR but breaks
    progressively at higher depth. That is consistent with T1/T2 decoherence, but four
    single runs are too few to confirm it.
    """
    import math
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    # Four measured data points: (ECR gates, measured P, theoretical P, label)
    data = [
        (2, 0.971, 1.000, '2-qubit Grover'),
        (39, 0.824, 0.945, '3-qubit Grover'),
        (113, 0.426, 0.961, '4-qubit Grover'),
        (570, 0.014, 0.953, 'd=4 structured\n(upper bound)'),
    ]

    ecr = [d[0] for d in data]
    measured = [d[1] for d in data]
    theoretical = [d[2] for d in data]

    # Multiplicative-model prediction: P = (1-p_2q)^N * theoretical, p_2q from iter-22 calibration
    p_2q = 0.0035
    model_x = list(range(1, 600))
    model_y = [(1 - p_2q) ** n * 0.96 for n in model_x]

    ax.semilogx(model_x, model_y, '--', color='#7f8c8d', linewidth=2,
                label=f'Multiplicative model (p_2q=0.0035 from iter-22 calibration)')
    ax.scatter(ecr, measured, s=180, color='#c0392b', edgecolors='black',
               linewidths=1.5, zorder=10, label='Measured on ibm_marrakesh')
    ax.scatter(ecr, theoretical, s=80, marker='^', color='#2ecc71', edgecolors='black',
               linewidths=1, zorder=9, label='Noiseless theoretical')

    for x, m, t, lbl in data:
        ax.annotate(lbl, xy=(x, m), textcoords='offset points',
                    xytext=(10, 8), fontsize=8, color='#c0392b')

    # Highlight breakdown region
    ax.axvspan(50, 200, alpha=0.1, color='orange',
               label='Where the simple error model stops fitting')

    ax.set_xlabel('ECR gates in transpiled circuit (log scale)', fontsize=11)
    ax.set_ylabel('P(measure marked state)', fontsize=11)
    ax.set_title('Real-hardware calibration: measured vs multiplicative noise prediction\n'
                 'Effective p_2q doubles between 39 and 113 ECR (one run per point, cause not confirmed)',
                 fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(1, 700)


def plot_hardware_results(ax=None):
    """Render real-hardware measurement histograms from committed JSON results."""
    import json
    from pathlib import Path

    if ax is None:
        _, ax = plt.subplots(figsize=(14, 6))

    jobs = [
        ('job-d89gb4as46sc73fajfcg', '2-qubit (2 ECR)', '|11⟩', 3, 1.00),
        ('job-d89ghutg7okc73eolhh0', '3-qubit (39 ECR)', '|111⟩', 7, 0.945),
        ('job-d89gpd1789is7393a0g0', '4-qubit (113 ECR)', '|1111⟩', 15, 0.961),
        ('job-d89gjcis46sc73fajptg', 'd=4 structured (570 ECR)', '|0001111⟩', 127, 0.953),
    ]

    panels = len(jobs)
    fig_ax = ax.figure
    ax.set_visible(False)
    sub_axes = fig_ax.subplots(1, panels, gridspec_kw={
        'left': ax.get_position().x0,
        'right': ax.get_position().x1,
        'bottom': ax.get_position().y0,
        'top': ax.get_position().y1,
        'wspace': 0.3,
    })

    for sub_ax, (job_dir, title, marked_label, marked_idx, theoretical) in zip(sub_axes, jobs):
        result_path = Path('hardware_results') / job_dir / f'{job_dir}-result.json'
        with open(result_path) as f:
            result = json.load(f)
        meas_val = result['__value__']['pub_results'][0]['__value__']['data']['__value__']['fields']['meas']['__value__']
        counts, num_bits = _decode_bitarray(meas_val)
        total = sum(counts.values())

        # Show top 8 bars (top 8 by count) so x-axis stays readable
        sorted_items = sorted(counts.items(), key=lambda x: -x[1])
        top_items = sorted_items[:8]
        # Make sure marked state is included even if not in top
        if marked_idx not in [it[0] for it in top_items]:
            marked_count = counts.get(marked_idx, 0)
            top_items.append((marked_idx, marked_count))

        labels = [format(i, f'0{num_bits}b') for i, _ in top_items]
        values = [c / total for _, c in top_items]
        colors = ['#c0392b' if i == marked_idx else '#3498db' for i, _ in top_items]

        sub_ax.bar(range(len(labels)), values, color=colors)
        sub_ax.axhline(theoretical, color='#2ecc71', linestyle='--', linewidth=1.5,
                       label=f'Theoretical {theoretical:.2f}')
        sub_ax.set_xticks(range(len(labels)))
        sub_ax.set_xticklabels(labels, rotation=45, fontsize=7)
        sub_ax.set_ylabel('P(measurement)', fontsize=9)
        sub_ax.set_title(title + f'\nMarked {marked_label}', fontsize=9)
        sub_ax.legend(loc='upper right', fontsize=8)
        sub_ax.set_ylim(0, max(1.0, max(values) * 1.1))


def plot_wallclock_comparison(ax=None):
    """Wall-clock time comparison: classical vs brute-force Aer vs structured Aer."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    print("Running wall-clock timing comparison...")
    from timing import time_classical_enum, time_bruteforce_grover, time_structured_grover

    cases = [(5, 4), (6, 5), (7, 5), (8, 6), (9, 7), (10, 8), (11, 8)]
    ds, t_classical, t_brute, t_struct = [], [], [], []
    for d, k in cases:
        tc, _ = time_classical_enum(d, k)
        br = time_bruteforce_grover(d, k)
        sr = time_structured_grover(d, k)
        if br['iter'] == 0:
            continue
        ds.append(d)
        t_classical.append(tc * 1000)
        t_brute.append(br['t_total'] * 1000)
        t_struct.append(sr['t_total'] * 1000)
        print(f"  d={d}: classical={tc*1000:.3f}ms brute={br['t_total']*1000:.1f}ms struct={sr['t_total']*1000:.1f}ms")

    ax.semilogy(ds, t_classical, '^-', color='#7f8c8d', linewidth=2, markersize=9,
                label='Classical brute-force enumeration')
    ax.semilogy(ds, t_brute, 's-', color='#e67e22', linewidth=2, markersize=9,
                label='Brute-force oracle (Aer simulator)')
    ax.semilogy(ds, t_struct, 'o-', color='#9b59b6', linewidth=2, markersize=9,
                label='Structured oracle (Aer simulator)')

    for d, tc, tb, ts in zip(ds, t_classical, t_brute, t_struct):
        if tb > 1000:
            ax.annotate(f"{tb/1000:.1f}s", xy=(d, tb), textcoords='offset points',
                        xytext=(8, 0), fontsize=8, color='#e67e22')
        if ts > 100:
            ax.annotate(f"{ts:.0f}ms", xy=(d, ts), textcoords='offset points',
                        xytext=(8, -10), fontsize=8, color='#9b59b6')

    ax.set_xlabel('Path depth d', fontsize=11)
    ax.set_ylabel('Wall-clock time (ms, log scale)', fontsize=11)
    ax.set_title("Measured wall-clock time vs problem size\n"
                 "(Aer simulator IS classical — quantum-vs-quantum comparison shows structured wins)",
                 fontsize=11)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')


def plot_structured_vs_bruteforce(ax=None):
    """Gate-count scaling: structured oracle vs brute-force phase-list oracle."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    print("Running structured-vs-bruteforce gate-count comparison...")
    from structured import run_structured_grover
    cases = [(5, 4), (6, 5), (7, 5), (8, 6), (9, 7), (10, 8), (11, 8)]
    ds, struct_gates, brute_gates, ratios, Ms = [], [], [], [], []
    for d, k in cases:
        r = run_structured_grover(d, k, shots=1024)
        ds.append(d)
        struct_gates.append(r['structured_gates_transpiled'])
        brute_gates.append(r['bruteforce_gates_transpiled'])
        ratios.append(r['gate_ratio'])
        Ms.append(r['n_marked_theoretical'])
        print(f"  d={d} k={k}: struct={r['structured_gates_transpiled']} "
              f"brute={r['bruteforce_gates_transpiled']} ratio={r['gate_ratio']:.1f}x")

    ax.semilogy(ds, struct_gates, 'o-', color='#9b59b6', linewidth=2, markersize=9,
                label='Structured oracle (compute weight + threshold)')
    ax.semilogy(ds, brute_gates, 's-', color='#e67e22', linewidth=2, markersize=9,
                label='Brute-force oracle (M phase flips)')

    for d, struct_g, brute_g, M, ratio in zip(ds, struct_gates, brute_gates, Ms, ratios):
        ax.annotate(f"M={M}", xy=(d, brute_g), textcoords='offset points',
                    xytext=(6, 8), fontsize=8, color='#e67e22')
        ax.annotate(f"{ratio:.0f}x", xy=(d, struct_g), textcoords='offset points',
                    xytext=(6, -14), fontsize=9, color='#9b59b6', weight='bold')

    ax.set_xlabel('Path depth d (qubits encoding path choice)', fontsize=11)
    ax.set_ylabel('Transpiled gate count (log scale)', fontsize=11)
    ax.set_title("Structured oracle vs brute-force phase-list oracle\n"
                 "(Hamming-weight threshold, full Grover circuit including diffusion)",
                 fontsize=11)
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3, which='both')


def make_all_plots(n_nodes=10, threshold=0.01, seed=42, save_to=None,
                   include_noise=True, include_structured=True, include_wallclock=True,
                   include_hardware=True):
    """Composite figure with all visualizations."""
    ag = generate_attack_graph(n_nodes=n_nodes, edge_density=0.7, seed=seed)

    from pathlib import Path
    if include_hardware and not Path('hardware_results').exists():
        include_hardware = False

    n_rows = 2 + int(include_noise) + int(include_structured) + int(include_wallclock) + 2 * int(include_hardware)
    height = 5.5 * n_rows
    fig = plt.figure(figsize=(17, height))
    height_ratios = [1] * n_rows
    gs = fig.add_gridspec(n_rows, 2, height_ratios=height_ratios,
                          hspace=0.4, wspace=0.25, top=1 - 1.3 / height)

    ax1 = fig.add_subplot(gs[0, 0])
    plot_attack_graph(ag, threshold=threshold, ax=ax1)

    ax2 = fig.add_subplot(gs[0, 1])
    plot_probability_distribution(ag, threshold=threshold, ax=ax2)

    row = 1
    ax3 = fig.add_subplot(gs[row, :])
    plot_speedup_curve([6, 8, 10, 12, 14, 16], threshold=threshold, seed=seed, ax=ax3)
    row += 1

    if include_noise:
        ax4 = fig.add_subplot(gs[row, :])
        plot_noise_degradation(ax=ax4)
        row += 1

    if include_structured:
        ax5 = fig.add_subplot(gs[row, :])
        plot_structured_vs_bruteforce(ax=ax5)
        row += 1

    if include_wallclock:
        ax6 = fig.add_subplot(gs[row, :])
        plot_wallclock_comparison(ax=ax6)
        row += 1

    if include_hardware:
        ax7 = fig.add_subplot(gs[row, :])
        plot_hardware_results(ax=ax7)
        row += 1
        # New 8th panel: hardware calibration curve
        if row < n_rows:
            ax8 = fig.add_subplot(gs[row, :])
            plot_hardware_calibration(ax=ax8)

    fig.suptitle("Quantum Amplitude Amplification on CVE-Weighted Attack Graphs",
                 fontsize=14, weight='bold', y=1 - 0.3 / height)

    if save_to:
        plt.savefig(save_to, dpi=130, bbox_inches='tight', facecolor='white')
        print(f"Saved figure to {save_to}")
    else:
        plt.show()


if __name__ == "__main__":
    save_path = sys.argv[1] if len(sys.argv) > 1 else "figure.png"
    make_all_plots(n_nodes=10, threshold=0.01, seed=42, save_to=save_path)
