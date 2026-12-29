# Getting Started

5-minute path from clone to "I see the demo work."

## What is this?

A quantum algorithm research project that applies Grover's amplitude
amplification to **finding high-probability attack paths in
CVE-weighted attack graphs**. The main piece is a *structured
oracle* that evaluates path probability directly on a quantum register
rather than enumerating marked indices classically — and a demonstration
of that architecture across binary trees, weighted log-probabilities,
and layered DAGs with merge points.

Read the abstract of `paper.md` for the formal pitch (~3500 words).
Read the bottom panel of `figure.png` for the bottom-line result.

## Prerequisites

- Python 3.10+ (developed on 3.13)
- Windows / macOS / Linux all fine
- ~5 GB RAM for default benchmarks, 32 GB for 5-layer DAG via MPS

## Install

```
git clone <this repo's URL>
cd <the folder it creates>
pip install qiskit qiskit-aer qiskit-ibm-runtime matplotlib networkx numpy
```

## 60-second sanity check

```
python run_all.py --skip-benchmarks
```

Should print 10 PASSing tests, regenerate `figure.png`, and list all
output files. Total time ~60 seconds.

## What you should see

**Tests passing:**
```
PASS test_attack_graph_reachable
PASS test_dijkstra_matches_exhaustive
PASS test_optimal_iterations_formula
PASS test_oracle_phase_flips_correctly
PASS test_grover_finds_marked_high_probability
PASS test_structured_increment_decrement
PASS test_structured_grover_recall
PASS test_structured_weighted_recall
PASS test_structured_graph_with_merge_points
PASS test_structured_graph_four_layer
```

**A 6-panel figure** at `figure.png` showing (top to bottom):
1. Attack graph topology with marked-path edges highlighted
2. Path probability distribution
3. Quantum query speedup vs classical brute force (synthetic and real EPSS edges)
4. Grover degradation under realistic noise (where the algorithm breaks)
5. Structured oracle gate count vs brute-force phase-list oracle (scales as O(d log d) vs O(M))
6. Wall-clock timing comparison (Aer simulator, not real quantum hardware)

## The 30-minute deep dive

If the sanity check works and you want to actually see the algorithms run:

```
python multiseed.py             # ~3 min, multi-seed statistical benchmark
python multiseed.py --epss      # ~3 min, same with real EPSS edge probabilities
python structured.py            # ~30s, Hamming-weight structured oracle scaling
python structured_weighted.py   # ~15s, weighted log-probability oracle
python structured_graph.py      # ~5 min, layered DAG (incl. 5-layer at 31 qubits)
python noisy.py                 # ~30s, noise sweep at fixed problem size
python timing.py                # ~1 min, wall-clock comparison
python hardware.py              # instant, IBM Quantum dry-run
```

## The path to actual quantum hardware

You can run on real IBM Quantum machines (free tier) with:

```
# One-time: get a free token at https://quantum.ibm.com
# Then either:
export IBM_QUANTUM_TOKEN=your_token_here
# Or save via:
python -c "from qiskit_ibm_runtime import QiskitRuntimeService; QiskitRuntimeService.save_account(channel='ibm_quantum', token='YOUR_TOKEN')"

# Then submit:
python hardware.py --submit
```

**Honest caveat**: the d=4 Hamming-weight circuit has depth ~2000 with
570 ECR gates after IBM-basis transpilation. At current Heron gate
fidelities (p_2q ≈ 1e-2), per-circuit success probability is ~0.003.
The noise-sweep panel of the figure predicts this. **The algorithm
needs either error correction or much smaller test cases for
deployable runs on today's hardware.**

## Project structure

```
attack_graph.py        Attack graph generator (synthetic or real-EPSS edges)
classical.py           Dijkstra + brute-force baselines
quantum.py             Qiskit Grover with phase-list oracle
noisy.py               Realistic noise model + degradation sweep
multiseed.py           Statistical benchmark across (size, seed) combinations
structured.py          Structured oracle: Hamming-weight predicate (paper §5.2)
structured_weighted.py Weighted log-prob oracle (paper §5.4)
structured_graph.py    Layered-DAG oracle with merge points (paper §5.5)
timing.py              Wall-clock comparison of all approaches
hardware.py            IBM Quantum integration (dry-run or submit)
visualize.py           Six-panel figure generator
tests.py               10 correctness tests
benchmark.py           Single-seed reference benchmark (legacy)
run_all.py             One-command runner
paper.md               Research paper draft
README.md              Full project documentation
GETTING_STARTED.md     This file
results*.csv           Saved benchmark data
epss_pool.json         11k real EPSS scores from FIRST.org
figure.png             Six-panel result figure
```

## If something breaks

- **`unknown instruction: Diagonal`**: you have an old Qiskit version, upgrade
  to 2.x.
- **`Insufficient memory to run circuit using the statevector simulator`**:
  you hit Aer's dense statevector ceiling (~30 qubits). The code auto-falls
  back to MPS above 28 qubits in `structured_graph.py`, but other modules
  may need explicit `method='matrix_product_state'` for very large
  circuits.
- **`Qiskit IBM Runtime: no account found`**: install credentials per the
  hardware section above, or just stick to dry-run mode (`python hardware.py`
  without `--submit`).
- Tests fail with shape/index errors: probably a Python 3.10+ feature
  (PEP 604 unions like `int | None`) used in code; upgrade Python.

## Where to go next

Reading order for understanding the project:
1. `GETTING_STARTED.md` (this file)
2. `figure.png` — the bottom-line visual result
3. `paper.md` abstract + Section 1 (Introduction)
4. `paper.md` Section 5 (the structured oracle)
5. Source code, starting with `structured_graph.py` (the most complete piece)

Reading order for picking up development:
1. `paper.md` Section 6 (Future Work) — what's not done
2. `tests.py` — the contract for correctness
3. `structured_graph.py` — the load-bearing implementation

## Status as of last iteration

- 14 modules, ~3500 lines
- 10 passing tests
- 6-panel figure with synthetic + real EPSS + noise + gate-count + wall-clock data
- Architecture validated through 31-qubit / 35k-gate circuits (5-layer DAG)
- Paper draft (~3500 words) workshop-ready
- All originally-load-bearing research claims have working empirical support
