"""Classical baselines for attack path analysis.

Two algorithms:
- best_path_dijkstra: finds the single max-probability path
- paths_above_threshold: brute-force enumeration of all paths exceeding threshold

The second is what Grover gives a quadratic speedup over in the oracle-query model.
"""
import networkx as nx
from attack_graph import AttackGraph, enumerate_paths


def best_path_dijkstra(ag: AttackGraph) -> tuple[list[int], float]:
    """Find max-probability path via Dijkstra on negative-log weights.

    max(prod p_i) == max(sum log p_i) == min(sum -log p_i)
    """
    path = nx.shortest_path(ag.graph, ag.start, ag.target, weight='neg_log')
    prob = 1.0
    for u, v in zip(path[:-1], path[1:]):
        prob *= ag.graph[u][v]['probability']
    return path, prob


def paths_above_threshold(
    ag: AttackGraph,
    threshold: float,
    max_length: int = 6,
) -> list[tuple[list[int], float]]:
    """Brute-force: enumerate all simple paths, filter by cumulative probability.

    Query complexity: O(N) where N = number of simple paths.
    """
    all_paths = enumerate_paths(ag, max_length)
    return [(p, pr) for p, pr in all_paths if pr >= threshold]
