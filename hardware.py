"""Run the structured oracle on real IBM Quantum hardware (free tier).

Dry-run mode (default): builds the circuit, transpiles for an IBM backend's
gate set + coupling map, prints what would be submitted, but does NOT
actually submit. Works without IBM Quantum credentials.

Live mode (--submit): requires IBM Quantum credentials. Either:
  - Set IBM_QUANTUM_TOKEN env var, or
  - Save credentials via `qiskit_ibm_runtime.QiskitRuntimeService.save_account(...)`
Submits to the least-busy backend with enough qubits, waits for results,
prints measurement histogram.

Usage:
    python hardware.py                 # dry-run on the Hamming-weight d=4 case
    python hardware.py --d 5           # dry-run d=5
    python hardware.py --submit        # actually submit to IBM Quantum
    python hardware.py --backend ibm_brisbane --submit
"""
import math
import os
import sys

from qiskit import QuantumCircuit, transpile

try:
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    RUNTIME_AVAILABLE = True
except ImportError:
    RUNTIME_AVAILABLE = False

from structured import build_structured_grover, optimal_iterations


# IBM Heron-class basis gates (current superconducting hardware)
IBM_BASIS = ['ecr', 'id', 'rz', 'sx', 'x', 'measure']


def get_credentials() -> dict | None:
    """Try to find IBM Quantum credentials. Returns dict or None."""
    if not RUNTIME_AVAILABLE:
        return None

    token = os.environ.get('IBM_QUANTUM_TOKEN')
    if token:
        # ibm_quantum_platform is the current channel name (2025+ rename).
        return {'channel': 'ibm_quantum_platform', 'token': token}

    try:
        service = QiskitRuntimeService()
        return {'service': service}
    except Exception:
        return None


def transpile_for_ibm(qc: QuantumCircuit, optimization_level: int = 3) -> QuantumCircuit:
    """Transpile to IBM hardware basis set without specifying a backend.

    Uses IBM Heron-style basis gates (ECR + single-qubit + RZ). Coupling
    map not specified so the circuit remains hardware-agnostic — actual
    backend transpilation happens at submission time.
    """
    return transpile(qc, basis_gates=IBM_BASIS, optimization_level=optimization_level)


def dry_run(d: int, k_threshold: int, shots: int = 1024) -> dict:
    """Build + transpile-for-IBM the structured oracle. Print what would submit."""
    n_marked = sum(math.comb(d, w) for w in range(k_threshold, d + 1))
    k = optimal_iterations(d, k_threshold)

    print(f"\n[Dry run] Structured oracle Grover on Hamming-weight d={d}, k>={k_threshold}")
    print(f"  N = 2^{d} = {2**d} paths, M = {n_marked} marked, optimal iter = {k}")

    if k == 0:
        print(f"  Skipping: optimal iterations = 0 (M/N too high for Grover to help)")
        return {'iter': 0, 'gates': 0}

    qc = build_structured_grover(d, k_threshold, k)
    qc_t = transpile_for_ibm(qc)

    print(f"\n  Logical qubits: {qc.num_qubits}")
    print(f"  Transpiled gate count (IBM basis): {sum(qc_t.count_ops().values())}")
    print(f"  Transpiled depth: {qc_t.depth()}")
    print(f"\n  Gate breakdown (IBM basis):")
    for gate, count in sorted(qc_t.count_ops().items(), key=lambda x: -x[1]):
        print(f"    {gate}: {count}")
    print(f"\n  Shots to request: {shots}")

    return {
        'iter': k,
        'gates': sum(qc_t.count_ops().values()),
        'depth': qc_t.depth(),
        'qubits': qc.num_qubits,
        'circuit': qc_t,
    }


def submit_live(d: int, k_threshold: int, shots: int = 1024,
                backend_name: str | None = None) -> dict:
    """Actually submit to IBM Quantum hardware. Requires credentials."""
    if not RUNTIME_AVAILABLE:
        print("ERROR: qiskit_ibm_runtime not installed. Run: pip install qiskit-ibm-runtime")
        return {'error': 'runtime_not_installed'}

    creds = get_credentials()
    if creds is None:
        print("ERROR: No IBM Quantum credentials found.")
        print("  Either set IBM_QUANTUM_TOKEN env var, or run:")
        print("    from qiskit_ibm_runtime import QiskitRuntimeService")
        print("    QiskitRuntimeService.save_account(channel='ibm_quantum', token='<your_token>')")
        print("  Get a free token at https://quantum.ibm.com")
        return {'error': 'no_credentials'}

    # Build circuit
    info = dry_run(d, k_threshold, shots)
    if info.get('iter', 0) == 0:
        return info

    # Get service + backend
    if 'service' in creds:
        service = creds['service']
    else:
        service = QiskitRuntimeService(**creds)

    if backend_name:
        backend = service.backend(backend_name)
    else:
        # Pick least-busy backend with enough qubits
        candidates = service.backends(min_num_qubits=info['qubits'], operational=True,
                                       simulator=False)
        if not candidates:
            print("ERROR: No operational backends with enough qubits")
            return {'error': 'no_backend'}
        backend = min(candidates, key=lambda b: b.status().pending_jobs)

    print(f"\n[Live submission] Backend: {backend.name}")
    print(f"  Pending jobs: {backend.status().pending_jobs}")
    print(f"  This will queue and may take minutes-to-hours depending on load.")

    # Re-transpile for this specific backend's coupling map
    qc_t = transpile(info['circuit'], backend=backend, optimization_level=3)

    sampler = SamplerV2(backend)
    job = sampler.run([qc_t], shots=shots)
    print(f"  Job ID: {job.job_id()}")
    print(f"  Status: {job.status()}")

    result = job.result()
    counts = result[0].data.meas.get_counts()
    print(f"\n  Top 10 measurement outcomes:")
    for bs, c in sorted(counts.items(), key=lambda x: -x[1])[:10]:
        print(f"    {bs}: {c}")

    return {
        'backend': backend.name,
        'job_id': job.job_id(),
        'counts': counts,
        'shots': shots,
    }


def build_tiny_grover() -> QuantumCircuit:
    """Smallest meaningful Grover for real-hardware demo: 2-qubit, mark |11>.

    Compiles to ~14 gates / depth ~9 on Heron r2. Theoretical P=1.00.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    qc.cz(0, 1)  # oracle
    qc.h(0); qc.h(1)
    qc.x(0); qc.x(1)
    qc.cz(0, 1)
    qc.x(0); qc.x(1)
    qc.h(0); qc.h(1)
    qc.measure_all()
    return qc


def build_4qubit_grover() -> QuantumCircuit:
    """4-qubit Grover marking |1111>, 3 iterations.

    Theoretical: M=1, N=16, theta=asin(sqrt(1/16))=0.2527,
    k_opt=round(pi/(4*0.2527)-0.5)=3. P(|1111>)=sin(7*theta)^2 ≈ 0.961.

    Target: ~150-200 CZ gates after transpilation — middle data point between
    iter-22 (39 CZ, model fits) and iter-23 (570 CZ, model breaks).
    """
    from qiskit.circuit.library import MCXGate
    qc = QuantumCircuit(4)
    qc.h(range(4))
    for _ in range(3):
        # Oracle: phase-flip |1111> via 4-controlled Z = H-MCX-H on last qubit
        qc.h(3)
        qc.mcx([0, 1, 2], 3)
        qc.h(3)
        # Diffusion
        qc.h(range(4))
        qc.x(range(4))
        qc.h(3)
        qc.mcx([0, 1, 2], 3)
        qc.h(3)
        qc.x(range(4))
        qc.h(range(4))
    qc.measure_all()
    return qc


def submit_4qubit(shots: int = 1024, backend_name: str | None = None) -> dict:
    """Submit 4-qubit Grover to IBM Quantum."""
    if not RUNTIME_AVAILABLE:
        return {'error': 'no_runtime'}
    creds = get_credentials()
    if creds is None:
        print("ERROR: No IBM Quantum credentials found.")
        return {'error': 'no_credentials'}

    qc = build_4qubit_grover()
    print(f"\n[4-qubit Grover hardware test]")
    print(f"  Circuit: 4 qubits, marks |1111>, 3 iterations")
    print(f"  Untranspiled depth: {qc.depth()}, gates: {sum(qc.count_ops().values())}")

    service = creds.get('service') or QiskitRuntimeService(**creds)
    if backend_name:
        backend = service.backend(backend_name)
    else:
        candidates = service.backends(min_num_qubits=4, operational=True, simulator=False)
        backend = min(candidates, key=lambda b: b.status().pending_jobs)

    print(f"  Backend: {backend.name} ({backend.status().pending_jobs} jobs queued)")
    qc_t = transpile(qc, backend=backend, optimization_level=3)
    print(f"  Transpiled: depth {qc_t.depth()}, gates {sum(qc_t.count_ops().values())}")
    for g, c in sorted(qc_t.count_ops().items(), key=lambda x: -x[1]):
        print(f"    {g}: {c}")

    sampler = SamplerV2(backend)
    print(f"\n  Submitting {shots} shots...")
    job = sampler.run([qc_t], shots=shots)
    print(f"  Job ID: {job.job_id()}")

    result = job.result()
    counts = result[0].data.meas.get_counts()
    total = sum(counts.values())
    print(f"\n  Results (top 8):")
    for bs, c in sorted(counts.items(), key=lambda x: -x[1])[:8]:
        pct = 100 * c / total
        marker = "  <- marked" if bs.replace(' ', '') == "1111" else ""
        print(f"    |{bs}>: {c} ({pct:.1f}%){marker}")

    p_marked = 0
    for k, c in counts.items():
        if k.replace(' ', '') == "1111":
            p_marked = c / total
    print(f"\n  Noiseless theoretical P(|1111>) = 0.961")
    print(f"  Measured P(|1111>) on {backend.name} = {p_marked:.3f}")
    return {'backend': backend.name, 'job_id': job.job_id(), 'counts': counts,
            'p_marked': p_marked, 'theoretical': 0.961}


def build_3qubit_grover() -> QuantumCircuit:
    """3-qubit Grover marking |111>, 2 iterations.

    Theoretical: M=1, N=8, theta=asin(sqrt(1/8))=0.361.
    Optimal iter = round(pi/(4*0.361)-0.5) = 2. P(|111>) = sin(5*theta)^2 = 0.945.

    This characterizes how Heron r2 handles slightly larger circuits than the
    2-qubit tiny case. Expected compiled depth ~40-80, ~6-10 CZ gates.
    """
    qc = QuantumCircuit(3)
    qc.h(0); qc.h(1); qc.h(2)
    for _ in range(2):
        # Oracle: phase-flip |111> via CCZ = H-CCX-H on target
        qc.h(2)
        qc.ccx(0, 1, 2)
        qc.h(2)
        # Diffusion: H X CCZ X H on all
        qc.h(0); qc.h(1); qc.h(2)
        qc.x(0); qc.x(1); qc.x(2)
        qc.h(2)
        qc.ccx(0, 1, 2)
        qc.h(2)
        qc.x(0); qc.x(1); qc.x(2)
        qc.h(0); qc.h(1); qc.h(2)
    qc.measure_all()
    return qc


def submit_tiny(shots: int = 1024, backend_name: str | None = None) -> dict:
    """Submit the tiny 2-qubit Grover to IBM Quantum hardware."""
    if not RUNTIME_AVAILABLE:
        print("ERROR: qiskit_ibm_runtime not installed.")
        return {'error': 'no_runtime'}

    creds = get_credentials()
    if creds is None:
        print("ERROR: No IBM Quantum credentials found.")
        print("Run: python -c \"from qiskit_ibm_runtime import QiskitRuntimeService; "
              "QiskitRuntimeService.save_account(channel='ibm_quantum_platform', "
              "token='YOUR_TOKEN', overwrite=True)\"")
        return {'error': 'no_credentials'}

    qc = build_tiny_grover()
    print(f"\n[Tiny Grover hardware test]")
    print(f"  Circuit: 2 qubits, marks |11>, 1 iteration")
    print(f"  Untranspiled depth: {qc.depth()}, gates: {sum(qc.count_ops().values())}")

    if 'service' in creds:
        service = creds['service']
    else:
        service = QiskitRuntimeService(**creds)

    if backend_name:
        backend = service.backend(backend_name)
    else:
        candidates = service.backends(min_num_qubits=2, operational=True, simulator=False)
        if not candidates:
            print("ERROR: No operational backends available")
            return {'error': 'no_backend'}
        backend = min(candidates, key=lambda b: b.status().pending_jobs)

    print(f"  Backend: {backend.name} ({backend.status().pending_jobs} jobs queued)")

    qc_t = transpile(qc, backend=backend, optimization_level=3)
    print(f"  Transpiled: depth {qc_t.depth()}, gates {sum(qc_t.count_ops().values())}")
    print(f"  Gate breakdown:")
    for g, c in sorted(qc_t.count_ops().items(), key=lambda x: -x[1]):
        print(f"    {g}: {c}")

    sampler = SamplerV2(backend)
    print(f"\n  Submitting {shots} shots...")
    job = sampler.run([qc_t], shots=shots)
    print(f"  Job ID: {job.job_id()}")
    print(f"  Status: {job.status()}")
    print(f"  (Waiting for result — may take minutes depending on queue)")

    result = job.result()
    counts = result[0].data.meas.get_counts()
    print(f"\n  Results (top 4):")
    sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
    total = sum(counts.values())
    for bs, c in sorted_counts[:4]:
        pct = 100 * c / total
        marker = ""
        if bs == "11":
            marker = "  <- marked state"
        print(f"    |{bs}>: {c:>5} ({pct:>5.1f}%){marker}")

    p_marked = counts.get("11", 0) / total
    print(f"\n  Noiseless theoretical P(|11>) = 1.00")
    print(f"  Measured P(|11>) on {backend.name} = {p_marked:.2f}")
    if p_marked > 0.5:
        print(f"  Result: Grover signal clearly above random baseline (0.25). Hardware works.")
    elif p_marked > 0.3:
        print(f"  Result: Marginally above random baseline. Hardware noisy but algorithm partially recoverable.")
    else:
        print(f"  Result: At or below random baseline. Circuit noise-dominated.")

    return {
        'backend': backend.name, 'job_id': job.job_id(),
        'counts': counts, 'shots': shots,
        'p_marked': p_marked, 'theoretical': 1.0,
    }


def submit_3qubit(shots: int = 1024, backend_name: str | None = None) -> dict:
    """Submit the 3-qubit Grover (mark |111>, 2 iterations) to IBM Quantum."""
    if not RUNTIME_AVAILABLE:
        print("ERROR: qiskit_ibm_runtime not installed.")
        return {'error': 'no_runtime'}

    creds = get_credentials()
    if creds is None:
        print("ERROR: No IBM Quantum credentials found.")
        return {'error': 'no_credentials'}

    qc = build_3qubit_grover()
    print(f"\n[3-qubit Grover hardware test]")
    print(f"  Circuit: 3 qubits, marks |111>, 2 iterations")
    print(f"  Untranspiled depth: {qc.depth()}, gates: {sum(qc.count_ops().values())}")

    service = creds.get('service') or QiskitRuntimeService(**creds)
    if backend_name:
        backend = service.backend(backend_name)
    else:
        candidates = service.backends(min_num_qubits=3, operational=True, simulator=False)
        if not candidates:
            print("ERROR: No operational backends available")
            return {'error': 'no_backend'}
        backend = min(candidates, key=lambda b: b.status().pending_jobs)

    print(f"  Backend: {backend.name} ({backend.status().pending_jobs} jobs queued)")
    qc_t = transpile(qc, backend=backend, optimization_level=3)
    print(f"  Transpiled: depth {qc_t.depth()}, gates {sum(qc_t.count_ops().values())}")
    print(f"  Gate breakdown:")
    for g, c in sorted(qc_t.count_ops().items(), key=lambda x: -x[1]):
        print(f"    {g}: {c}")

    sampler = SamplerV2(backend)
    print(f"\n  Submitting {shots} shots...")
    job = sampler.run([qc_t], shots=shots)
    print(f"  Job ID: {job.job_id()}")
    print(f"  Status: {job.status()}")

    result = job.result()
    counts = result[0].data.meas.get_counts()
    print(f"\n  Results (top 8):")
    sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
    total = sum(counts.values())
    for bs, c in sorted_counts[:8]:
        pct = 100 * c / total
        marker = "  <- marked state" if bs.replace(' ', '') == "111" else ""
        print(f"    |{bs}>: {c:>5} ({pct:>5.1f}%){marker}")

    p_marked = counts.get("111", 0) / total
    # Find the right key (Qiskit may include spaces or different ordering)
    for k in counts:
        if k.replace(' ', '') == "111":
            p_marked = counts[k] / total
            break

    print(f"\n  Noiseless theoretical P(|111>) = 0.945")
    print(f"  Measured P(|111>) on {backend.name} = {p_marked:.3f}")
    if p_marked > 0.5:
        print(f"  Result: Strong Grover signal above random baseline (0.125). Hardware works at d=3.")
    elif p_marked > 0.25:
        print(f"  Result: Partial signal — hardware noise meaningful but algorithm partially recoverable.")
    else:
        print(f"  Result: Below random baseline. Circuit noise-dominated at d=3 on this hardware.")

    return {'backend': backend.name, 'job_id': job.job_id(), 'counts': counts,
            'shots': shots, 'p_marked': p_marked, 'theoretical': 0.945}


def main():
    args = sys.argv[1:]
    submit = '--submit' in args
    tiny = '--tiny' in args
    d = 4
    k_threshold = 4
    backend = None
    i = 0
    while i < len(args):
        if args[i] == '--d':
            d = int(args[i + 1])
            i += 2
        elif args[i] == '--k':
            k_threshold = int(args[i + 1])
            i += 2
        elif args[i] == '--backend':
            backend = args[i + 1]
            i += 2
        else:
            i += 1

    if submit and '--4q' in args:
        submit_4qubit(backend_name=backend)
    elif submit and '--3q' in args:
        submit_3qubit(backend_name=backend)
    elif submit and tiny:
        submit_tiny(backend_name=backend)
    elif submit:
        submit_live(d, k_threshold, backend_name=backend)
    elif tiny:
        qc = build_tiny_grover()
        print(f"\n[Tiny Grover dry-run] 2 qubits, mark |11>, 1 iteration")
        print(f"  Untranspiled depth: {qc.depth()}, gates: {sum(qc.count_ops().values())}")
        qc_t = transpile(qc, basis_gates=IBM_BASIS, optimization_level=3)
        print(f"  IBM-basis transpiled depth: {qc_t.depth()}")
        print(f"  IBM-basis gates: {dict(qc_t.count_ops())}")
        print(f"\n  To submit on hardware: python hardware.py --tiny --submit")
    else:
        info = dry_run(d, k_threshold)
        print(f"\n  This is a dry run. To actually submit:")
        print(f"    1. Get a free IBM Quantum token: https://quantum.ibm.com")
        print(f"    2. Save: python -c \"from qiskit_ibm_runtime import QiskitRuntimeService; "
              f"QiskitRuntimeService.save_account(channel='ibm_quantum_platform', "
              f"token='TOKEN', overwrite=True)\"")
        print(f"    3. Run: python hardware.py --tiny --submit  (4-qubit minimum-viable demo)")
        print(f"    or:     python hardware.py --submit          (full structured-oracle circuit)")


if __name__ == "__main__":
    main()
