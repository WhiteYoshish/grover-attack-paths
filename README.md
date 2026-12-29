# Grover search for attack paths

Can a quantum search algorithm find the most likely ways into a network without checking every route? This project
builds that idea, measures it, and shows where it breaks.

**Short answer:** on paper it needs far fewer lookups. In practice it isn't faster today. Ordinary code won at every
size timed here.

*Original work: May 2026.*

![Results](figure.png)

## How it works

An attack graph maps the steps an attacker could take from one weakness to the next. Here, each step is weighted by how
likely it is to be exploited, using real scores from the public [EPSS](https://www.first.org/epss/) dataset or synthetic
ones. Grover's algorithm then searches for the paths whose total probability is above a threshold.

## Results

| Question | Answer |
|---|---|
| Does it need fewer lookups than brute force? | Yes. On average 5x to 420x fewer on synthetic weights (6 to 18 nodes). With real EPSS scores the gain is 1.3x to 3.2x smaller. |
| Is it faster in real time? | No. Classical enumeration beat the simulated quantum version at every size timed. |
| Does it survive noise? | Not for long. In the noise model, recall drops to about half near current hardware error rates. |

Four circuits were also run once each on a real IBM quantum computer (`ibm_marrakesh`, May 24, 2026):

| Circuit | Chance of the right answer |
|---|---|
| 2-qubit Grover demo | 97.1% |
| 3-qubit Grover demo | 82.4% |
| 4-qubit Grover demo | 42.6% |
| Structured oracle (the research circuit) | 1.4% or less, mostly noise |

The first three are small Grover demos, not attack graph searches. Raw job files are in `hardware_results/`.

## Limits

- The main benchmark lists every path with ordinary code first, then runs the quantum search over that list. That rules
  out a real end-to-end speedup.
- A second version, the structured oracle, skips that step. It works on small graphs in simulation only.
- The graph shapes are random, not taken from real networks.
- The literature check was a single pass, so nothing here is claimed to be new. `paper.md` is a draft and has not been
  peer-reviewed.

## Run it

```
pip install -r requirements.txt
python tests.py                      # 10 tests, about a minute
python run_all.py --skip-benchmarks  # tests plus the figure
```

`GETTING_STARTED.md` covers the rest, and `paper.md` has the full method and numbers.

## How it was made

The project is from May 2026, and all four IBM hardware runs were on May 24, 2026. In December 2026 I made this copy to
publish: I removed my IBM account ID, corrected some wording and redrew the chart. Redrawing it re-measured the timings, which
came out about the same.

Claude, Anthropic's AI model, wrote the code and the paper draft under my direction.
