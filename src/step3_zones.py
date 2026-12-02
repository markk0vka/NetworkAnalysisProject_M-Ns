"""Task C: evacuation zones (Louvain) and assembly points.

Run (from the Project folder):
    python src/step3_zones.py            # resolution sweep is read from cache if it exists
    python src/step3_zones.py --sweep    # recompute the resolution sweep (~3 min)

Outputs:
    data/processed/zones.csv                    osmid, zone
    data/processed/assembly_points.csv          zone, osmid, n_danger, mean_dist
    results/zones_summary.csv                   per zone: size, danger nodes, assembly point
    results/zones_resolution_sweep.csv          resolution sweep
    results/figures/zones_resolution_sweep.png
    results/figures/zones_map.png               whole city + zoom on the coast

SWAP POINTS - nothing to edit once tasks A and B are done:
    1. Graph (task A). If data/processed/graph.graphml exists, the graph is
       read from there and shortest paths use "travel_time".
       Otherwise a temporary graph is built here, weight "length".
    2. Danger zone (task B). If data/processed/danger_nodes.csv exists, it is used:
         * column tsunami_zone (red/yellow/safe): danger = red,
           assembly points only in safe (beyond the yellow zone);
         * only column danger: assembly points at least BUFFER_M from danger.
       Until then a PLACEHOLDER is used: danger = southern 20% of nodes, buffer BUFFER_M.
"""
import colorsys
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle
from sklearn.metrics import normalized_mutual_info_score as nmi

# ============================================================ settings
HERE = Path(__file__).resolve().parent.parent          # Project folder
DATA = HERE / "data" / "honolulu"
OUT = HERE / "data" / "processed"
RES_DIR = HERE / "results"
FIG = RES_DIR / "figures"
GRAPH_FILE = OUT / "graph.graphml"                     # output of task A
DANGER_FILE = OUT / "danger_nodes.csv"                 # output of task B
SWEEP_FILE = RES_DIR / "zones_resolution_sweep.csv"

RESOLUTIONS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
CHOSEN_RESOLUTION = 0.3      # why 0.3: see report/task_C_zones.pdf
N_SEEDS = 20                 # Louvain runs per resolution (stability + best partition)
BUFFER_M = 500               # margin from the danger zone until task B gives the yellow zone
DANGER_SHARE_TEMP = 0.20     # placeholder danger zone: share of southernmost nodes

# ============================================================ 1. graph
def load_graph_a():
    """Graph from task A. GraphML stores node ids as text, so they are converted
    back to integer osmid (the same type as in danger_nodes.csv)."""
    G = nx.read_graphml(GRAPH_FILE)
    return nx.relabel_nodes(G, int)


if GRAPH_FILE.exists():                    # SWAP POINT 1: graph from task A
    load_graph = load_graph_a
    WEIGHT = "travel_time"
    GRAPH_SOURCE = "task A graph, weight = travel_time"
else:
    load_graph = None
    WEIGHT = "length"
    GRAPH_SOURCE = "PLACEHOLDER graph, weight = length"


def load_graph_temp():
    """Temporary graph until task A: undirected simple graph, LCC, weight = length.

    Parallel edges are merged keeping the shortest length; self-loops are removed.
    Nodes keep coordinates x, y (needed for maps and the placeholder danger zone).
    """
    nodes = pd.read_csv(DATA / "node_list.csv")
    edges = pd.read_csv(DATA / "edge_list.csv")
    G = nx.Graph()
    for row in nodes.itertuples():
        G.add_node(row.osmid, x=row.x, y=row.y)
    for u, v, length in zip(edges["u"], edges["v"], edges["length"]):
        if u == v:
            continue
        if not G.has_edge(u, v) or G[u][v]["length"] > length:
            G.add_edge(u, v, length=length)
    largest = max(nx.connected_components(G), key=len)
    return G.subgraph(largest).copy()


# ============================================================ 2. danger zone
def load_danger(G):
    """SWAP POINT 2. Returns (danger, allowed, source description).

    danger  - nodes to evacuate;
    allowed - nodes where an assembly point may be placed.
    """
    if DANGER_FILE.exists():
        df = pd.read_csv(DANGER_FILE).set_index("osmid").reindex(list(G))
        if "tsunami_zone" in df.columns:
            danger = set(df.index[df["tsunami_zone"] == "red"])
            allowed = set(df.index[df["tsunami_zone"] == "safe"])
            return danger, allowed, "official red zone; assembly points beyond yellow zone"
        danger = set(df.index[df["danger"].fillna(False).astype(bool)])
        return danger, buffer_allowed(G, danger), f"task B, buffer {BUFFER_M} m"

    ys = pd.Series({v: G.nodes[v]["y"] for v in G})
    danger = set(ys[ys <= ys.quantile(DANGER_SHARE_TEMP)].index)
    return danger, buffer_allowed(G, danger), \
        f"PLACEHOLDER (southern {DANGER_SHARE_TEMP:.0%} of nodes), buffer {BUFFER_M} m"


def buffer_allowed(G, danger):
    """Safe nodes at least BUFFER_M metres (along roads) from the nearest danger node."""
    dist = nx.multi_source_dijkstra_path_length(G, danger, weight="length")
    return {v for v in G if v not in danger and dist[v] >= BUFFER_M}


# ============================================================ 3. Louvain
def louvain(G, resolution, seed):
    # weight=None: zones are found from topology only (what connects to what).
    # length is NOT passed: in Louvain a weight means connection strength, and a long
    # road is not "stronger" than a short one, so length as a weight would distort it.
    return nx.community.louvain_communities(G, weight=None, resolution=resolution, seed=seed)


def mean_pairwise_nmi(partitions, order):
    """Mean NMI over all pairs of partitions: 1 = always identical, 0 = nothing in common."""
    labs = []
    for p in partitions:
        zone_of = {v: i for i, comm in enumerate(p) for v in comm}
        labs.append([zone_of[v] for v in order])
    scores = [nmi(labs[i], labs[j]) for i in range(len(labs)) for j in range(i + 1, len(labs))]
    return float(np.mean(scores))


def resolution_sweep(G):
    order, rows = list(G), []
    for r in RESOLUTIONS:
        parts = [louvain(G, r, s) for s in range(N_SEEDS)]
        ks = [len(p) for p in parts]
        rows.append({"resolution": r, "zones_mean": np.mean(ks), "zones_min": min(ks),
                     "zones_max": max(ks),
                     "modularity": np.mean([nx.community.modularity(G, p) for p in parts]),
                     "nmi_between_seeds": mean_pairwise_nmi(parts, order)})
        print(f"    resolution={r:<5} zones {min(ks)}-{max(ks)}  "
              f"Q={rows[-1]['modularity']:.3f}  NMI={rows[-1]['nmi_between_seeds']:.3f}")
    return pd.DataFrame(rows)


def best_partition(G, resolution):
    """N_SEEDS runs; keep the partition with the highest modularity."""
    parts = [louvain(G, resolution, s) for s in range(N_SEEDS)]
    Q = [nx.community.modularity(G, p) for p in parts]
    best = parts[int(np.argmax(Q))]
    # number zones west to east so the labels on the map are easier to read
    best = sorted(best, key=lambda c: np.mean([G.nodes[v]["x"] for v in c]))
    return best, max(Q), mean_pairwise_nmi(parts, list(G))


# ============================================================ 4. assembly points
def assembly_points(G, partition, danger, allowed):
    """For each zone with danger nodes: the allowed node of that zone with the smallest
    sum of shortest path distances to the zone's danger nodes (closeness restricted to
    the danger zone). If the zone has no allowed nodes (it lies entirely on the coast),
    search among all allowed nodes.
    """
    rows = []
    for zone, comm in enumerate(partition):
        zone_danger = comm & danger
        if not zone_danger:
            continue                         # nobody to evacuate in this zone
        candidates = (comm & allowed) or allowed
        total = dict.fromkeys(candidates, 0.0)
        for d in zone_danger:                # Dijkstra from every danger node of the zone
            dist = nx.single_source_dijkstra_path_length(G, d, weight=WEIGHT)
            for c in candidates:
                total[c] += dist[c]
        best = min(total, key=total.get)
        rows.append({"zone": zone, "osmid": best, "n_danger": len(zone_danger),
                     "mean_dist": total[best] / len(zone_danger), "inside_zone": best in comm})
    return pd.DataFrame(rows)


# ============================================================ 5. figures
def zone_colors(G, partition, zone_of):
    """Colour per zone: neighbouring zones (a road between them) get different colours,
    and each colour is used as rarely as possible."""
    palette = zone_palette(len(partition))
    neighbours = {i: set() for i in range(len(partition))}
    for u, v in G.edges():
        a, b = zone_of[u], zone_of[v]
        if a != b:
            neighbours[a].add(b)
            neighbours[b].add(a)
    choice, used = {}, {i: 0 for i in range(len(palette))}
    for z in sorted(neighbours, key=lambda z: -len(neighbours[z])):   # most-connected first
        banned = {choice[n] for n in neighbours[z] if n in choice}
        free = [i for i in range(len(palette)) if i not in banned]
        best = min(free, key=lambda i: (used[i], i))
        choice[z], used[best] = best, used[best] + 1
    return [palette[choice[z]] for z in range(len(partition))]


def zone_palette(n):
    """Zone colours without red, orange, brown and pink hues (red marks the danger zone)
    and without greys (grey marks roads between zones)."""
    def ok(c):
        h, s, _ = colorsys.rgb_to_hsv(*c[:3])
        return s > 0.25 and 0.12 < h < 0.80   # yellow-green, green, cyan, blue, purple
    base = [c for c in plt.cm.tab20.colors + plt.cm.tab20b.colors + plt.cm.tab20c.colors if ok(c)]
    rng = np.random.default_rng(1)
    rng.shuffle(base)                        # so similar colours are not adjacent in the list
    return base


def draw_network(ax, G, zone_of, colors, danger, ap, label_zones, partition, node_size,
                 buffer_nodes=()):
    pos = {v: (G.nodes[v]["x"], G.nodes[v]["y"]) for v in G}
    # roads inside a zone in the zone colour, roads between zones in grey
    segs, cols = [], []
    for u, v in G.edges():
        segs.append([pos[u], pos[v]])
        cols.append(colors[zone_of[u]] if zone_of[u] == zone_of[v] else (0.8, 0.8, 0.8))
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.7, alpha=0.7, zorder=1))
    # danger zone: soft red halo under the circles
    dn = np.array([pos[v] for v in danger])
    ax.scatter(dn[:, 0], dn[:, 1], s=node_size * 8, c="#d62728", alpha=0.15,
               edgecolors="none", zorder=0, label="red zone (evacuate)")
    # yellow (extreme) zone: soft yellow halo; no assembly points here
    if len(buffer_nodes):
        bn = np.array([pos[v] for v in buffer_nodes])
        ax.scatter(bn[:, 0], bn[:, 1], s=node_size * 8, c="#ffcc00", alpha=0.30,
                   edgecolors="none", zorder=0, label="yellow zone (buffer, no assembly points)")
    # nodes (intersections): circles in their zone colour
    order = list(G)
    xy = np.array([pos[v] for v in order])
    ax.scatter(xy[:, 0], xy[:, 1], s=node_size, c=[colors[zone_of[v]] for v in order],
               edgecolors="white", linewidths=0.3, zorder=2, label="node (intersection)")
    pts = np.array([pos[v] for v in ap["osmid"]])
    ax.scatter(pts[:, 0], pts[:, 1], marker="*", s=190, c="black", edgecolors="white",
               linewidths=0.8, zorder=5, label="assembly point (safe zone)")
    if label_zones:
        for i, comm in enumerate(partition):
            cx, cy = np.mean([pos[v] for v in comm], axis=0)
            ax.text(cx, cy, str(i), fontsize=7, weight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
    ax.set_aspect(1 / np.cos(np.radians(21.3)))   # 1 deg of longitude is shorter than 1 deg of latitude
    ax.set_xticks([])
    ax.set_yticks([])


def plot_map(G, partition, danger, ap, title_note, resolution=CHOSEN_RESOLUTION, save=True,
             allowed=None):
    """Map: whole city + zoomed coast. save=False only returns the figure (for the notebook).

    If allowed is given, nodes that are neither danger nor allowed (the yellow buffer
    zone) are highlighted in yellow.
    """
    buffer_nodes = set(G) - set(danger) - set(allowed) if allowed is not None else set()
    zone_of = {v: i for i, c in enumerate(partition) for v in c}
    colors = zone_colors(G, partition, zone_of)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8.5),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    draw_network(ax1, G, zone_of, colors, danger, ap, True, partition, node_size=7,
                 buffer_nodes=buffer_nodes)
    ax1.autoscale()
    ax1.set_title(f"Whole city: {len(partition)} evacuation zones", fontsize=12)

    # zoom window: all danger nodes + assembly points with a margin
    focus = [G.nodes[v] for v in danger] + [G.nodes[v] for v in ap["osmid"]]
    xs, ys = [p["x"] for p in focus], [p["y"] for p in focus]
    pad = 0.006
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + 2 * pad
    ax1.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="black", lw=1.2, ls="--"))

    draw_network(ax2, G, zone_of, colors, danger, ap, False, partition, node_size=22,
                 buffer_nodes=buffer_nodes)
    ax2.set_xlim(x0, x1)
    ax2.set_ylim(y0, y1)
    # label: which zones a point serves (one point may serve several zones);
    # labels alternate above/below so neighbouring labels do not overlap
    groups = ap.groupby("osmid")["zone"].apply(list)
    order = sorted(groups.index, key=lambda v: G.nodes[v]["x"])
    for k, osmid in enumerate(order):
        p = G.nodes[osmid]
        zones = groups[osmid]
        text = ("zone " if len(zones) == 1 else "zones ") + ", ".join(map(str, zones))
        ax2.annotate(text, (p["x"], p["y"]), xytext=(6, 9 if k % 2 == 0 else -15),
                     textcoords="offset points", fontsize=8,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax2.set_title("Zoom: danger zone and assembly points", fontsize=12)
    ax2.legend(loc="lower left", fontsize=9)

    fig.suptitle(f"Evacuation zones (Louvain, resolution={resolution}) and assembly points"
                 f"\n{title_note}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))      # leave room for the suptitle
    if save:
        fig.savefig(FIG / "zones_map.png", dpi=200)
        plt.close(fig)
    return fig


def plot_sweep(df, chosen=CHOSEN_RESOLUTION, save=True):
    """Resolution sweep plot. save=False only returns the figure (for the notebook)."""
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(df["resolution"], df["zones_mean"], "o-", color="tab:blue", label="number of zones")
    ax1.fill_between(df["resolution"], df["zones_min"], df["zones_max"], color="tab:blue", alpha=0.15)
    ax1.set_xlabel("Louvain resolution")
    ax1.set_ylabel("number of zones", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(df["resolution"], df["nmi_between_seeds"], "s--", color="tab:orange", label="NMI between seeds")
    ax2.plot(df["resolution"], df["modularity"], "^:", color="tab:green", label="modularity")
    ax2.set_ylabel("NMI / modularity")
    ax2.set_ylim(0.6, 1.0)
    ax1.axvline(chosen, color="gray", lw=0.8)
    fig.legend(loc="lower right", bbox_to_anchor=(0.88, 0.15), fontsize=8)
    ax1.set_title("Choosing resolution: number of zones and stability")
    fig.tight_layout()
    if save:
        fig.savefig(FIG / "zones_resolution_sweep.png", dpi=200)
        plt.close(fig)
    return fig


# ============================================================ saving
def save_results(partition, danger, ap):
    """zones.csv and assembly_points.csv (for task D) + per-zone summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"osmid": v, "zone": i} for i, c in enumerate(partition) for v in c]
    pd.DataFrame(rows).to_csv(OUT / "zones.csv", index=False)
    ap.round(1).to_csv(OUT / "assembly_points.csv", index=False)
    summary = pd.DataFrame({"zone": range(len(partition)),
                            "n_nodes": [len(c) for c in partition],
                            "n_danger": [len(c & danger) for c in partition]})
    summary = summary.merge(ap[["zone", "osmid"]].rename(columns={"osmid": "assembly_point"}),
                            on="zone", how="left")
    summary["assembly_point"] = summary["assembly_point"].astype("Int64")   # keep ids as integers
    summary.to_csv(RES_DIR / "zones_summary.csv", index=False)


# ============================================================ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    print("1. Graph")
    G = load_graph() if load_graph else load_graph_temp()
    print(f"    source: {GRAPH_SOURCE}")
    print(f"    {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("2. Danger zone")
    danger, allowed, danger_source = load_danger(G)
    print(f"    source: {danger_source}")
    print(f"    danger: {len(danger)} nodes ({len(danger) / len(G):.1%}), "
          f"allowed assembly point locations: {len(allowed)}")

    print("3. Resolution sweep")
    if "--sweep" in sys.argv or not SWEEP_FILE.exists():
        sweep = resolution_sweep(G)
        sweep.round(3).to_csv(SWEEP_FILE, index=False)
    else:
        sweep = pd.read_csv(SWEEP_FILE)
        print(f"    read from cache {SWEEP_FILE.name} (recompute with --sweep)")
    plot_sweep(sweep)

    print("4. Louvain zones")
    partition, Q, stab = best_partition(G, CHOSEN_RESOLUTION)
    sizes = sorted(map(len, partition))
    print(f"    resolution={CHOSEN_RESOLUTION}: {len(partition)} zones, size {sizes[0]}-{sizes[-1]} "
          f"nodes, modularity={Q:.3f}, NMI between seeds={stab:.3f}")

    print("5. Assembly points")
    ap = assembly_points(G, partition, danger, allowed)
    save_results(partition, danger, ap)
    unit = "s" if WEIGHT == "travel_time" else "m"
    print(f"    {len(ap)} zones with danger nodes; point outside its zone: {(~ap['inside_zone']).sum()}")
    print(ap.rename(columns={"mean_dist": f"mean_dist_{unit}"}).round(0).to_string(index=False))

    print("6. Map")
    plot_map(G, partition, danger, ap, f"graph: {GRAPH_SOURCE}; danger zone: {danger_source}",
             allowed=allowed)
    print("    done: results/figures/zones_map.png")


if __name__ == "__main__":
    main()
