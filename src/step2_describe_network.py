"""Urban Honolulu network description: numbers for the "Network description" and
"Network statistics" slides.

Run (from the Project folder):  python src/step2_describe_network.py
Prints statistics to the terminal and saves results/figures/degree_distribution.png
"""
from pathlib import Path

import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent   # Project folder
FIG = HERE / "results" / "figures"
DATA = HERE / "data" / "honolulu"   # Harvard Dataverse version

nodes = pd.read_csv(DATA / "node_list.csv")
edges = pd.read_csv(DATA / "edge_list.csv")

print("=" * 60)
print("1. RAW DATA (as stored in the files)")
print("=" * 60)
print(f"node_list.csv: {len(nodes)} rows, columns: {list(nodes.columns)}")
print(f"edge_list.csv: {len(edges)} rows, columns: {list(edges.columns)}")
print(f"one-way (oneway=True): {edges['oneway'].sum()} of {len(edges)}")
print(f"parallel roads between the same pair of intersections (key>0): {(edges['key'] > 0).sum()}")
print(f"bridges: {edges['bridge'].notna().sum()},  tunnels: {edges['tunnel'].notna().sum()}")
print("\nroad types (highway):")
print(edges["highway"].value_counts().head(10).to_string())
print("\nintersection tags (highway in node_list):")
print(nodes["highway"].value_counts().to_string())

print("\n" + "=" * 60)
print("2. ORIGINAL NETWORK: directed multigraph")
print("=" * 60)
D = nx.MultiDiGraph()
D.add_nodes_from(nodes["osmid"])
D.add_edges_from(zip(edges["u"], edges["v"]))
print(f"N = {D.number_of_nodes()},  E = {D.number_of_edges()}")

print("\n" + "=" * 60)
print("3. OUR NETWORK: undirected, unweighted, unipartite, simple")
print("=" * 60)
G = nx.Graph(D)  # drop directions and parallel edges
G.remove_edges_from(nx.selfloop_edges(G))
print(f"N = {G.number_of_nodes()},  E = {G.number_of_edges()}")

comps = sorted(nx.connected_components(G), key=len, reverse=True)
print(f"connected components: {len(comps)}")
print(f"largest component: {len(comps[0])} nodes ({len(comps[0]) / G.number_of_nodes():.1%})")
print(f"other components: {[len(c) for c in comps[1:]]}")

L = G.subgraph(comps[0]).copy()
N, E = L.number_of_nodes(), L.number_of_edges()
degrees = [d for _, d in L.degree()]

print("\n" + "=" * 60)
print("4. STATISTICS OF THE LARGEST COMPONENT (used from here on)")
print("=" * 60)
print(f"nodes N        = {N}")
print(f"edges E        = {E}")
print(f"average degree = {2 * E / N:.2f}")
print(f"density        = {nx.density(L):.5f}")
print(f"min / max degree = {min(degrees)} / {max(degrees)}")
print(f"global clustering (transitivity) = {nx.transitivity(L):.4f}")
print(f"average clustering               = {nx.average_clustering(L):.4f}")
print(f"degree assortativity             = {nx.degree_assortativity_coefficient(L):.3f}")
print("computing shortest paths (about a minute)...")
print(f"average path length = {nx.average_shortest_path_length(L):.2f}")
print(f"diameter            = {nx.diameter(L)}")

print("\nnumber of intersections per degree:")
deg_counts = pd.Series(degrees).value_counts().sort_index()
for k, c in deg_counts.items():
    print(f"  degree {k}: {c:5d}  ({c / N:.1%})")

# Degree distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(deg_counts.index, deg_counts.values / N, color="tab:blue")
ax.set_xlabel("degree k (how many road segments meet at an intersection)")
ax.set_ylabel("fraction of nodes p(k)")
ax.set_title(f"Urban Honolulu: degree distribution (N={N}, avg degree={2 * E / N:.2f})")
ax.set_xticks(deg_counts.index)
fig.tight_layout()
fig.savefig(FIG / "degree_distribution.png", dpi=150)
print("\nsaved degree_distribution.png")
