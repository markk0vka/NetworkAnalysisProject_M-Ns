"""
Task 2 of the final plan: relief of bottlenecks with a SECOND assembly point   (src/step5_relief.py)

This file does NOT replace the bottleneck code - it imports its functions and reuses them.

What it does
  1. baseline: the normal part-D calculation (one assembly point per zone)
  2. for each chosen zone: pick the best 2nd assembly point among the safe nodes of the zone
     (the one that minimises the total travel time when every danger node goes to the nearer of the two points)
  3. re-run routes and loads: each danger node of the zone goes to the nearer of its two points
  4. compare before / after: max bottleneck score, top-5 bottlenecks, travel time to the assembly point
  5. save the tables and a before/after map for every changed zone

Inputs (real files are required): graph.graphml, danger_nodes.csv, zones.csv, assembly_points.csv

Usage
  python src/step5_relief.py                    # zones 19, 14, 12
  python src/step5_relief.py --zones 19         # only Waikiki
"""

import argparse

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm

import step4_bottlenecks as bn


# --------------------------------------------------------------------------------------
# Step 1-2: choose the second assembly point of a zone
# --------------------------------------------------------------------------------------
def choose_second_ap(G, danger_in_zone, safe_in_zone, ap1, weight):
    """
    Try every safe node of the zone as the 2nd assembly point and keep the best one.
    cost(c) = sum over the zone's danger nodes n of  min( time(n -> ap1), time(n -> c) )
    """
    candidates = [c for c in safe_in_zone if c != ap1]          # the first point stays as it is
    if not candidates or not danger_in_zone:
        return None
    d_ap1 = nx.single_source_dijkstra_path_length(G, ap1, weight=weight)
    cost = np.zeros(len(candidates))
    for n in danger_in_zone:
        d_n = nx.single_source_dijkstra_path_length(G, n, weight=weight)    # undirected: time(n->c) = time(c->n)
        cost += np.minimum(d_ap1[n], [d_n[c] for c in candidates])          # each node uses the nearer point
    return candidates[int(cost.argmin())]


# --------------------------------------------------------------------------------------
# Step 3: new assignment (danger node -> nearer of the two points) and re-run
# --------------------------------------------------------------------------------------
def assign_with_second_points(G, danger, assembly, zones, second, weight):
    """Same as the normal assignment, but in zones that got a 2nd point each danger node picks the nearer one."""
    targets = bn.assign_targets(G, danger, assembly, zones, weight)    # baseline: node -> assembly point of its zone
    for zone, ap2 in second.items():
        d1 = nx.single_source_dijkstra_path_length(G, assembly[zone], weight=weight)
        d2 = nx.single_source_dijkstra_path_length(G, ap2, weight=weight)
        for n in danger:
            if zones.get(n) == zone:
                targets[n] = assembly[zone] if d1[n] <= d2[n] else ap2
    return targets


# --------------------------------------------------------------------------------------
# Step 4: before / after numbers
# --------------------------------------------------------------------------------------
def summary_rows(G, edge_df, routes, zone_danger, second, weight, scenario, targets=None):
    """One row per changed zone + one row for the whole city."""
    div = 60.0 if weight == "travel_time" else 1.0              # seconds -> minutes (or metres if no travel_time)
    keys = list(zip(edge_df["u"], edge_df["v"]))
    score = dict(zip(keys, edge_df["bottleneck_score"]))
    load = dict(zip(keys, edge_df["load"]))
    name = dict(zip(keys, edge_df["name"]))
    rows = []
    for zone, nodes in zone_danger.items():
        used = {bn.edge_key(a, b) for n in nodes for a, b in zip(routes[n][:-1], routes[n][1:])}   # edges of this zone's routes
        worst = max(used, key=lambda k: score[k])
        times = np.array([nx.path_weight(G, routes[n], weight) for n in nodes]) / div
        rows.append(dict(scope=f"zone {zone}", scenario=scenario, danger_nodes=len(nodes),
                         max_bottleneck_score=score[worst], load_at_max=load[worst], top_bottleneck=name[worst],
                         mean_time=times.mean(), max_time=times.max(),
                         nodes_to_new_ap=int(sum(targets[n] == second[zone] for n in nodes)) if targets else 0))
    w = edge_df.loc[edge_df["bottleneck_score"].idxmax()]
    rows.append(dict(scope="whole city", scenario=scenario, danger_nodes=len(routes),
                     max_bottleneck_score=w["bottleneck_score"], load_at_max=w["load"], top_bottleneck=w["name"]))
    return rows


# --------------------------------------------------------------------------------------
# Step 5: before / after map of one zone
# --------------------------------------------------------------------------------------
def _draw_panel(ax, G, edge_df, norm, cmap, box, zone_danger_nodes, old_aps, new_aps, title):
    """One map panel: network in grey, edges coloured by bottleneck score, danger nodes, assembly points."""
    keys = list(zip(edge_df["u"], edge_df["v"]))
    score = dict(zip(keys, edge_df["bottleneck_score"]))
    ax.add_collection(LineCollection(bn._segments(G, keys), colors="#d4d4d4", linewidths=0.4, zorder=1))
    used = sorted((k for k in keys if score[k] > 0), key=lambda k: score[k])        # low -> high, strongest on top
    s = np.asarray(norm(np.array([score[k] for k in used])))
    ax.add_collection(LineCollection(bn._segments(G, used), colors=cmap(s), linewidths=0.8 + 3 * s, zorder=2))
    xy = lambda nodes: ([G.nodes[n]["x"] for n in nodes], [G.nodes[n]["y"] for n in nodes])
    ax.scatter(*xy(zone_danger_nodes), s=6, c="red", alpha=0.4, zorder=3, label="danger nodes")
    ax.scatter(*xy(old_aps), marker="*", s=260, c="gold", edgecolors="black", zorder=5, label="assembly point")
    if new_aps:
        ax.scatter(*xy(new_aps), marker="*", s=260, c="deepskyblue", edgecolors="black", zorder=5, label="2nd assembly point")
    # ring + value on the worst edge inside the map window
    x0, x1, y0, y1 = box
    inside = [k for k in keys if x0 <= G.nodes[k[0]]["x"] <= x1 and y0 <= G.nodes[k[0]]["y"] <= y1]
    worst = max(inside, key=lambda k: score[k])
    mx, my = (G.nodes[worst[0]]["x"] + G.nodes[worst[1]]["x"]) / 2, (G.nodes[worst[0]]["y"] + G.nodes[worst[1]]["y"]) / 2
    ax.scatter(mx, my, s=220, facecolors="none", edgecolors="black", linewidths=1.5, zorder=6)
    ax.set_title(f"{title}\nmax bottleneck score = {score[worst]:.1f}")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ys = [d["y"] for _, d in G.nodes(data=True)]
    ax.set_aspect(1 / np.cos(np.radians(np.mean(ys))) if max(map(abs, ys)) <= 90 else "equal")   # lon/lat correction
    ax.set_axis_off()


def plot_before_after(G, zone, zones, before_df, after_df, zone_danger_nodes, old_ap, new_ap, path):
    """Two panels with the SAME colour scale so that before / after are directly comparable."""
    zone_nodes = [n for n, z in zones.items() if z == zone and n in G]
    xs = [G.nodes[n]["x"] for n in zone_nodes]
    ys = [G.nodes[n]["y"] for n in zone_nodes]
    mx, my = 0.1 * (max(xs) - min(xs)), 0.1 * (max(ys) - min(ys))
    box = (min(xs) - mx, max(xs) + mx, min(ys) - my, max(ys) + my)                  # zoom on the zone
    vmax = max(before_df["bottleneck_score"].max(), after_df["bottleneck_score"].max())
    norm, cmap = PowerNorm(gamma=0.5, vmin=0, vmax=vmax), plt.cm.YlOrRd
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    _draw_panel(axes[0], G, before_df, norm, cmap, box, zone_danger_nodes, [old_ap], [], f"Zone {zone}: before (1 assembly point)")
    _draw_panel(axes[1], G, after_df, norm, cmap, box, zone_danger_nodes, [old_ap], [new_ap], f"Zone {zone}: after (+ 2nd assembly point)")
    axes[0].legend(loc="lower left", fontsize=8)
    axes[1].legend(loc="lower left", fontsize=8)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.7, label="bottleneck score = load / capacity")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Run everything
# --------------------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Relief of bottlenecks with a second assembly point")
    parser.add_argument("--zones", type=int, nargs="+", default=[19, 14, 12], help="zones that get a 2nd point")
    args = parser.parse_args()

    G, danger, assembly, zones = bn.load_inputs(strict=True)            # real files only
    weight = bn.pick_weight(G)
    unit = "min" if weight == "travel_time" else "m"
    bn.PROC.mkdir(parents=True, exist_ok=True)
    bn.FIG.mkdir(parents=True, exist_ok=True)

    # zones to change (skip zones without an assembly point, i.e. without danger nodes)
    chosen = [z for z in args.zones if z in assembly]
    for z in set(args.zones) - set(chosen):
        print(f"[note] zone {z} has no assembly point -> skipped")
    zone_danger = {z: [n for n in danger if zones.get(n) == z] for z in chosen}
    safe_ids = set(pd.read_csv(bn.PROC / "danger_nodes.csv").loc[lambda d: d["tsunami_zone"] == "safe", "osmid"].astype(int))
    zone_safe = {z: [n for n, zz in zones.items() if zz == z and n in G and n in safe_ids] for z in chosen}

    # 1) baseline = normal part-D result
    before_df, _, routes0 = bn.run_bottleneck_analysis(G, danger, assembly, zones, weight=weight, with_betweenness=False)

    # 2) best second assembly point per zone
    second = {}
    for z in chosen:
        ap2 = choose_second_ap(G, zone_danger[z], zone_safe[z], assembly[z], weight)
        if ap2 is None:
            print(f"[note] zone {z}: no candidate for a 2nd point -> skipped")
        else:
            second[z] = ap2
            print(f"zone {z}: 2nd assembly point = node {ap2} (1st = {assembly[z]})")
    zone_danger = {z: zone_danger[z] for z in second}

    # 3) re-run routes and loads with the second points
    targets = assign_with_second_points(G, danger, assembly, zones, second, weight)
    routes1 = bn.find_routes(G, targets, weight)
    edge_load1, _ = bn.compute_loads(routes1)
    after_df = bn.build_edge_table(G, edge_load1, None, set(assembly.values()) | set(second.values()))

    # 4) before / after tables
    table = pd.DataFrame(
        summary_rows(G, before_df, routes0, zone_danger, second, weight, "before")
        + summary_rows(G, after_df, routes1, zone_danger, second, weight, "after", targets))
    table = table.sort_values(["scope", "scenario"], key=lambda c: c.map({"before": 0, "after": 1}) if c.name == "scenario" else c)
    top5 = pd.concat([bn.select_top(before_df, 5).assign(scenario="before"),
                      bn.select_top(after_df, 5).assign(scenario="after")])
    table["nodes_to_new_ap"] = table["nodes_to_new_ap"].astype("Int64")       # whole numbers (empty for the city row)
    table.to_csv(bn.PROC / "relief_before_after.csv", index=False)
    top5.to_csv(bn.PROC / "relief_top5.csv", index=False)
    after_df.to_csv(bn.PROC / "relief_edge_loads_after.csv", index=False)

    # 5) maps (one per changed zone)
    for z in second:
        plot_before_after(G, z, zones, before_df, after_df, zone_danger[z], assembly[z], second[z],
                          bn.FIG / f"relief_zone_{z}.png")

    # summary
    print(f"\n=== before / after (time in {unit}) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print("\n=== top-5 bottlenecks ===")
    print(top5[["scenario", "rank", "name", "capacity", "load", "bottleneck_score"]].to_string(index=False))
    for z in second:
        b = table[(table.scope == f"zone {z}") & (table.scenario == "before")].iloc[0]
        a = table[(table.scope == f"zone {z}") & (table.scenario == "after")].iloc[0]
        drop = 100 * (1 - a.max_bottleneck_score / b.max_bottleneck_score)
        print(f"\nZone {z}: a second assembly point lowers the max bottleneck score from "
              f"{b.max_bottleneck_score:.1f} to {a.max_bottleneck_score:.1f} ({drop:.0f}% lower); "
              f"mean time to the assembly point {b.mean_time:.1f} -> {a.mean_time:.1f} {unit}; "
              f"{int(a.nodes_to_new_ap)} of {int(a.danger_nodes)} danger nodes use the new point.")
    print(f"\nsaved tables to {bn.PROC} and maps to {bn.FIG}")


if __name__ == "__main__":
    main()
