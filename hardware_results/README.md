# Hardware Results — Raw Job Exports

Permanent record of all four IBM Quantum hardware submissions. Each
sub-directory contains two files exported directly from IBM's dashboard:

- `*-info.json` — backend, timestamps, cost, circuit definition (encoded),
  execution parameters
- `*-result.json` — measurement outcomes as a BitArray (base64-encoded),
  decodable with qiskit

## Run index

| Sub-dir | Iteration | Circuit | ECR gates | Result |
|---|---|---|---|---|
| `job-d89gb4as46sc73fajfcg` | 20 | 2-qubit Grover, mark \|11⟩ | 2 | 0.971 |
| `job-d89ghutg7okc73eolhh0` | 22 | 3-qubit Grover, mark \|111⟩, 2 iter | 39 | 0.824 |
| `job-d89gpd1789is7393a0g0` | 25 | 4-qubit Grover, mark \|1111⟩, 3 iter | 113 | 0.426 |
| `job-d89gjcis46sc73fajptg` | 23 | d=4 Hamming-weight structured oracle | 570 | ≤0.014 |

All four ran on **ibm_marrakesh** (Heron r2, 156 physical qubits,
us-east region) on 2026-05-24.

## Why this matters

These exports outlive the IBM dashboard. Even if your account expires,
your job pages get archived, or IBM changes the dashboard UI, the
measurement data here is durable JSON that can be re-decoded with
qiskit at any time. They are the project's primary-source record of
real-hardware validation.

## Decoding the results

```python
import json
import base64
import numpy as np

with open('job-d89gb4as46sc73fajfcg/job-d89gb4as46sc73fajfcg-result.json') as f:
    result = json.load(f)

# BitArray ndarray is base64-encoded numpy
array_b64 = result['__value__']['pub_results'][0]['__value__']['data']['__value__']['fields']['meas']['__value__']['array']['__value__']
# Use qiskit's BitArray.from_dict for proper reconstruction:
from qiskit.primitives.containers.bit_array import BitArray
ba = BitArray.from_dict(result['__value__']['pub_results'][0]['__value__']['data']['__value__']['fields']['meas']['__value__'])
counts = ba.get_counts()
print(counts)
```

## Privacy note

The `user_id` field in the `*-info.json` files was replaced with `REMOVED`
before publishing. Nothing else in them was changed.
