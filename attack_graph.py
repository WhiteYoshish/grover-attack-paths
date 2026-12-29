"""Attack graph generator with edge weights from real or synthetic CVE distributions.

Models an offensive-security attack graph:
- Nodes = system states (initial foothold, intermediate privilege levels, target)
- Edges = exploits with probability-of-success weights
- Edge probabilities either:
  - Sampled from real EPSS scores (FIRST.org dataset, 11k stratified sample), or
  - Drawn from Beta(2, 5) as a smooth synthetic approximation
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import networkx as nx


_EPSS_POOL_CACHE: list[float] | None = None


def load_epss_pool(path: str | Path | None = None) -> list[float]:
    """Load EPSS score pool. Cached after first load."""
    global _EPSS_POOL_CACHE
    if _EPSS_POOL_CACHE is not None:
        return _EPSS_POOL_CACHE

    if path is None:
        path = Path(__file__).parent / 'epss_pool.json'
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"EPSS pool not found at {path}. "
            f"Either fetch it (see README) or pass use_real_epss=False."
        )
    with path.open() as f:
        _EPSS_POOL_CACHE = json.load(f)
    return _EPSS_POOL_CACHE


@dataclass
class AttackGraph:
    graph: nx.DiGraph
    start: int
    target: int

    @property
    def n_nodes(self) -> int:
        return self.graph.number_of_nodes()

    @property
    def n_edges(self) -> int:
        return self.graph.number_of_edges()


def _sample_edge_probability(
    rng: np.random.Generator,
    use_real_epss: bool,
    epss_pool: list[float] | None,
) -> float:
    """Draw one edge probability from either real EPSS pool or Beta(2,5)."""
    if use_real_epss:
        if epss_pool is None:
            epss_pool = load_epss_pool()
        return float(epss_pool[rng.integers(0, len(epss_pool))])
    return float(rng.beta(2, 5))


def generate_attack_graph(
    n_nodes: int = 8,
    edge_density: float = 0.7,
    seed: int | None = None,
    use_real_epss: bool = False,
) -> AttackGraph:
    """Generate a directed attack graph.

    Forward edges only (u < v) to keep the graph acyclic and ensure
    paths from 0 (start) to n-1 (target) terminate.

    use_real_epss=True samples edge probabilities from the real-world EPSS
    score pool (FIRST.org, stratified 11k sample). False uses Beta(2,5).
    """
    rng = np.random.default_rng(seed)
    pool = load_epss_pool() if use_real_epss else None

    G = nx.DiGraph()
    G.add_nodes_from(range(n_nodes))

    for u in range(n_nodes):
        for v in range(u + 1, n_nodes):
            if rng.random() < edge_density:
                p = _sample_edge_probability(rng, use_real_epss, pool)
                G.add_edge(u, v, probability=p, neg_log=-math.log(max(p, 1e-9)))

    if not nx.has_path(G, 0, n_nodes - 1):
        for i in range(n_nodes - 1):
            if not G.has_edge(i, i + 1):
                p = _sample_edge_probability(rng, use_real_epss, pool)
                G.add_edge(i, i + 1, probability=p, neg_log=-math.log(max(p, 1e-9)))

    return AttackGraph(graph=G, start=0, target=n_nodes - 1)


def enumerate_paths(ag: AttackGraph, max_length: int = 6) -> list[tuple[list[int], float]]:
    """Return all simple paths from start to target with cumulative probability."""
    results = []
    for path in nx.all_simple_paths(ag.graph, ag.start, ag.target, cutoff=max_length):
        prob = 1.0
        for u, v in zip(path[:-1], path[1:]):
            prob *= ag.graph[u][v]['probability']
        results.append((path, prob))
    return results
