"""Draws the Urban Honolulu road network: nodes = intersections, edges = road segments.

Run (from the Project folder):
    python src/step2_map.py
Output: results/figures/honolulu_map.png
"""
from pathlib import Path

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Paths are relative to this script's folder, so it works from any working directory
HERE = Path(__file__).resolve().parent.parent   # Project folder
FIG = HERE / "results" / "figures"
DATA = HERE / "data" / "honolulu"

# 1. Read the two tables
nodes = pd.read_csv(DATA / "node_list.csv")
edges = pd.read_csv(DATA / "edge_list.csv")

# 2. Build the network: undirected, unweighted
G = nx.Graph()
G.add_nodes_from(nodes["osmid"])
G.add_edges_from(zip(edges["u"], edges["v"]))
G.remove_edges_from(nx.selfloop_edges(G))

# Keep only the largest connected component
largest = max(nx.connected_components(G), key=len)
G = G.subgraph(largest).copy()
print("nodes:", G.number_of_nodes(), " edges:", G.number_of_edges())

# 3. Position of each intersection = its coordinates (x = longitude, y = latitude)
pos = {row["osmid"]: (row["x"], row["y"]) for _, row in nodes.iterrows()}

# 4. Draw
fig, ax = plt.subplots(figsize=(14, 9))
nx.draw_networkx_edges(G, pos, ax=ax, width=0.5, edge_color="gray")
nx.draw_networkx_nodes(G, pos, ax=ax, node_size=2, node_color="tab:blue")
ax.set_aspect(1 / 0.93)  # keep the city from looking squashed (Honolulu latitude ~21 deg)
ax.set_title("Urban Honolulu road network (nodes = intersections, edges = road segments)")
ax.axis("off")
fig.tight_layout()
fig.savefig(FIG / "honolulu_map.png", dpi=150)
print("saved", FIG / "honolulu_map.png")
