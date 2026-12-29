"""Import attack graphs from external data sources.

Lets the project run on realistic graph topology, not just synthetic random DAGs.
Two supported input formats:

  CSV: lines of `source,target,probability` (or `source,target,cve_id` with
  CVE→EPSS lookup from the pool).

  JSON: `{"start": N, "target": M, "edges": [{"source":..,"target":..,"probability":..}, ...]}`

A small sample CSV and sample JSON are provided alongside this module.
"""
import csv
import json
import math
from pathlib import Path
import networkx as nx

from attack_graph import AttackGraph, load_epss_pool


def load_csv(path: str | Path, start: int = 0, target: int | None = None) -> AttackGraph:
    """Load attack graph from CSV.

    Expected columns: source, target, probability (third column may also be
    a CVE ID like "CVE-2024-12345" — EPSS pool lookup is approximate).
    """
    path = Path(path)
    G = nx.DiGraph()
    epss_pool = None

    with path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = int(row['source'])
            v = int(row['target'])
            third = row.get('probability') or row.get('cve_id') or row.get('cve')
            if third is None:
                raise ValueError(f"CSV row missing probability/cve column: {row}")

            # Try direct probability first
            try:
                p = float(third)
            except ValueError:
                # Looks like a CVE ID — pick a representative EPSS value.
                # In a real deployment you'd hit the EPSS API by CVE; here we
                # just sample from the pool for demonstration.
                if epss_pool is None:
                    epss_pool = load_epss_pool()
                # Use hash of CVE id to make lookup deterministic
                p = epss_pool[hash(third) % len(epss_pool)]
                p = float(p)

            G.add_node(u)
            G.add_node(v)
            G.add_edge(u, v, probability=p, neg_log=-math.log(max(p, 1e-9)))

    if target is None:
        # Default: target = highest-numbered node
        target = max(G.nodes)

    return AttackGraph(graph=G, start=start, target=target)


def load_json(path: str | Path) -> AttackGraph:
    """Load attack graph from JSON. Expected schema:
        {"start": int, "target": int, "edges": [{"source": int, "target": int, "probability": float}, ...]}
    """
    path = Path(path)
    with path.open() as f:
        data = json.load(f)

    G = nx.DiGraph()
    for edge in data['edges']:
        u = int(edge['source'])
        v = int(edge['target'])
        p = float(edge['probability'])
        G.add_node(u)
        G.add_node(v)
        G.add_edge(u, v, probability=p, neg_log=-math.log(max(p, 1e-9)))

    return AttackGraph(graph=G, start=int(data['start']), target=int(data['target']))


def make_enterprise_topology(
    n_dmz: int = 2,
    n_internal: int = 3,
    n_admin: int = 2,
    seed: int = 42,
) -> AttackGraph:
    """Synthetic-but-realistic enterprise topology: DMZ -> internal -> admin layers.

    Models a flat network with three privilege tiers. Cross-tier edges
    represent privilege-escalation exploits with EPSS-realistic probabilities.

    Vertices: 1 (start, external attacker) + n_dmz + n_internal + n_admin + 1 (target).
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    pool = load_epss_pool()

    G = nx.DiGraph()
    start = 0
    target_id = 1 + n_dmz + n_internal + n_admin

    G.add_node(start)
    dmz_nodes = list(range(1, 1 + n_dmz))
    internal_nodes = list(range(1 + n_dmz, 1 + n_dmz + n_internal))
    admin_nodes = list(range(1 + n_dmz + n_internal, 1 + n_dmz + n_internal + n_admin))
    G.add_node(target_id)
    for n in dmz_nodes + internal_nodes + admin_nodes:
        G.add_node(n)

    def add_edge(u, v):
        p = float(pool[rng.integers(0, len(pool))])
        G.add_edge(u, v, probability=p, neg_log=-math.log(max(p, 1e-9)))

    # External attacker → DMZ (relatively easy, multiple entry points)
    for d in dmz_nodes:
        add_edge(start, d)
    # DMZ → Internal (harder, but multiple paths)
    for d in dmz_nodes:
        for i in internal_nodes:
            if rng.random() < 0.7:
                add_edge(d, i)
    # Internal → Admin (hardest, fewer paths)
    for i in internal_nodes:
        for a in admin_nodes:
            if rng.random() < 0.5:
                add_edge(i, a)
    # Admin → target (compromised goal)
    for a in admin_nodes:
        add_edge(a, target_id)

    # Ensure connectivity
    if not nx.has_path(G, start, target_id):
        # Add a direct path: start → dmz[0] → internal[0] → admin[0] → target
        if not G.has_edge(start, dmz_nodes[0]):
            add_edge(start, dmz_nodes[0])
        if not G.has_edge(dmz_nodes[0], internal_nodes[0]):
            add_edge(dmz_nodes[0], internal_nodes[0])
        if not G.has_edge(internal_nodes[0], admin_nodes[0]):
            add_edge(internal_nodes[0], admin_nodes[0])
        if not G.has_edge(admin_nodes[0], target_id):
            add_edge(admin_nodes[0], target_id)

    return AttackGraph(graph=G, start=start, target=target_id)


# --- Sample data writers (for demonstration / testing) ---

def write_sample_csv(path: str = 'sample_attack_graph.csv'):
    """Create a small sample attack graph CSV."""
    rows = [
        {'source': 0, 'target': 1, 'probability': 0.45},
        {'source': 0, 'target': 2, 'probability': 0.32},
        {'source': 1, 'target': 3, 'probability': 0.65},
        {'source': 1, 'target': 4, 'probability': 0.18},
        {'source': 2, 'target': 3, 'probability': 0.41},
        {'source': 2, 'target': 4, 'probability': 0.27},
        {'source': 3, 'target': 5, 'probability': 0.55},
        {'source': 4, 'target': 5, 'probability': 0.38},
    ]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['source', 'target', 'probability'])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {path}")


def write_sample_json(path: str = 'sample_attack_graph.json'):
    data = {
        'start': 0,
        'target': 5,
        'edges': [
            {'source': 0, 'target': 1, 'probability': 0.45},
            {'source': 0, 'target': 2, 'probability': 0.32},
            {'source': 1, 'target': 3, 'probability': 0.65},
            {'source': 1, 'target': 4, 'probability': 0.18},
            {'source': 2, 'target': 3, 'probability': 0.41},
            {'source': 2, 'target': 4, 'probability': 0.27},
            {'source': 3, 'target': 5, 'probability': 0.55},
            {'source': 4, 'target': 5, 'probability': 0.38},
        ],
    }
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Wrote {path}")


def demo():
    """Demonstrate the importer on all three input modes."""
    print("\n[Import-graph demo]")

    write_sample_csv()
    write_sample_json()

    print("\n1. CSV import:")
    ag_csv = load_csv('sample_attack_graph.csv', start=0, target=5)
    print(f"   {ag_csv.n_nodes} nodes, {ag_csv.n_edges} edges, start={ag_csv.start}, target={ag_csv.target}")

    print("\n2. JSON import:")
    ag_json = load_json('sample_attack_graph.json')
    print(f"   {ag_json.n_nodes} nodes, {ag_json.n_edges} edges, start={ag_json.start}, target={ag_json.target}")

    print("\n3. Enterprise topology generator:")
    ag_ent = make_enterprise_topology(n_dmz=2, n_internal=3, n_admin=2)
    print(f"   {ag_ent.n_nodes} nodes ({ag_ent.n_edges} edges)")
    print(f"   start={ag_ent.start}, target={ag_ent.target}")
    print(f"   Number of simple paths start->target:")
    from attack_graph import enumerate_paths
    paths = enumerate_paths(ag_ent, max_length=6)
    print(f"     {len(paths)} simple paths")
    high_prob = [p for p in paths if p[1] > 0.001]
    print(f"     {len(high_prob)} with P(success) > 0.001")
    if high_prob:
        best = max(high_prob, key=lambda x: x[1])
        print(f"   Best path: {best[0]} with P={best[1]:.6f}")

    print("\nAll importers working. Pass any AttackGraph instance to classical or quantum modules.")


if __name__ == "__main__":
    demo()
