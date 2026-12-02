"""Visualisation in the style of the TA example (Chicago): green = two-way roads,
red = one-way roads.

Makes two figures:
  viz_geo.png    - real coordinates (looks like a city map)
  viz_force.png  - force-directed layout, like the TA example ("ridiculogram")

Run (from the Project folder):  python src/step2_visualization.py
"""
from pathlib import Path

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent.parent   # Project folder
FIG = HERE / "results" / "figures"
DATA = HERE / "data" / "honolulu"

nodes = pd.read_csv(DATA / "node_list.csv")
edges = pd.read_csv(DATA / "edge_list.csv")

# (u, v) pairs from the directed data; a road is two-way if both u->v and v->u exist
directed = set(zip(edges["u"], edges["v"]))
directed = {(u, v) for u, v in directed if u != v}
bi, one = set(), set()
for u, v in directed:
    pair = (min(u, v), max(u, v))
    (bi if (v, u) in directed else one).add(pair)
one -= bi
print(f"directed edges (unique u->v): {len(directed)}")
print(f"bi-directional roads:  {len(bi)}")
print(f"one-directional roads: {len(one)}")
print(f"check: 2*{len(bi)} + {len(one)} = {2 * len(bi) + len(one)}")

G = nx.Graph()
G.add_edges_from(bi, kind="bi")
G.add_edges_from(one, kind="one")
G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
print(f"largest component: N={G.number_of_nodes()}, E={G.number_of_edges()}")

GREEN, RED = "#2e8b2e", "#d62728"
legend = [
    Line2D([0], [0], color=GREEN, lw=2, label=f"Bi-directional ({len(bi)} edges)"),
    Line2D([0], [0], color=RED, lw=2, label=f"One-directional ({len(one)} edges)"),
]


def draw(pos, filename, title, aspect=None):
    fig, ax = plt.subplots(figsize=(12, 10))
    for kind, color, width, z in [("bi", GREEN, 0.5, 1), ("one", RED, 0.9, 2)]:
        segs = [(pos[u], pos[v]) for u, v, k in G.edges(data="kind") if k == kind]
        ax.add_collection(LineCollection(segs, colors=color, linewidths=width, zorder=z))
    ax.autoscale()
    if aspect:
        ax.set_aspect(aspect)
    ax.axis("off")
    ax.set_title(title, fontsize=14)
    ax.legend(handles=legend, loc="lower left", fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / filename, dpi=150)
    plt.close(fig)
    print("saved", filename)


# 1. Geographic coordinates
geo = {r.osmid: (r.x, r.y) for r in nodes.itertuples()}
draw(geo, "viz_geo.png", "Urban Honolulu road network (geographic layout)", aspect=1 / 0.93)

# 2. Force-directed (layout from connections only, coordinates are not used)
print("computing force-directed layout (1-2 min)...")
force = nx.spring_layout(G, iterations=200, seed=42)
draw(force, "viz_force.png", "Urban Honolulu road network (force-directed layout)")
