"""Task B (Step 1): classify every intersection by official tsunami zone.

Run (from the Project folder, with the geotest environment):
    python src/step1_danger_zones.py
Inputs:
    data/processed/graph.graphml          graph from task A (nodes with x, y)
    data/tsunami/tsunami_zones.geojson    Hawaii Statewide GIS, "Tsunami Evacuation - All Zones"
Outputs:
    data/processed/danger_nodes.csv       osmid, tsunami_zone (red/yellow/safe), danger
    results/figures/danger_zones_map.png
"""
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from shapely.geometry import Point
from shapely.prepared import prep


PROJECT_DIR = Path(__file__).resolve().parents[1]
GRAPH_FILE = PROJECT_DIR / "data" / "processed" / "graph.graphml"   # output of task A
ZONE_FILE = PROJECT_DIR / "data" / "tsunami" / "tsunami_zones.geojson"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_CSV = OUTPUT_DIR / "danger_nodes.csv"
OUTPUT_MAP = PROJECT_DIR / "results" / "figures" / "danger_zones_map.png"
OUTPUT_NETWORK_MAP = PROJECT_DIR / "results" / "figures" / "danger_zones_network.png"

ZONE_STYLE = {   # colour for nodes / edges of each zone
    "red": "#d62728",
    "yellow": "#e6a800",
    "safe": "#8c8c8c",
}


def load_nodes() -> pd.DataFrame:
    """Nodes of the task A graph (largest connected component) with coordinates."""
    G = nx.read_graphml(GRAPH_FILE)
    return pd.DataFrame(
        [{"osmid": node, "x": data["x"], "y": data["y"]} for node, data in G.nodes(data=True)]
    ).astype({"osmid": "string"})


def classify_nodes(nodes: pd.DataFrame, zones: gpd.GeoDataFrame) -> pd.DataFrame:
    red_zones = zones.loc[
        zones["zone_type"] == "Tsunami Evacuation Zone", "geometry"
    ]
    yellow_zones = zones.loc[
        zones["zone_type"] == "Extreme Tsunami Evacuation Zone", "geometry"
    ]

    red_prepared = [prep(geometry) for geometry in red_zones if not geometry.is_empty]
    yellow_prepared = [
        prep(geometry) for geometry in yellow_zones if not geometry.is_empty
    ]

    classifications = []
    for longitude, latitude in nodes[["x", "y"]].itertuples(index=False, name=None):
        point = Point(longitude, latitude)
        if any(zone.contains(point) for zone in red_prepared):
            classifications.append("red")
        elif any(zone.contains(point) for zone in yellow_prepared):
            classifications.append("yellow")
        else:
            classifications.append("safe")

    result = nodes[["osmid"]].copy()
    result["tsunami_zone"] = classifications
    result["danger"] = result["tsunami_zone"].eq("red")
    return result


def plot_zones(zones: gpd.GeoDataFrame, nodes: pd.DataFrame, output_map: Path) -> None:
    zone_colors = {
        "Tsunami Evacuation Zone": "#ef5350",
        "Extreme Tsunami Evacuation Zone": "#ffca28",
        "Tsunami Safe Zone": "#9e9e9e",
    }

    fig, ax = plt.subplots(figsize=(10, 12))
    for zone_type, color in zone_colors.items():
        subset = zones.loc[zones["zone_type"] == zone_type]
        if not subset.empty:
            subset.plot(ax=ax, color=color, alpha=0.48, edgecolor="none")

    node_geometry = gpd.GeoSeries(
        [Point(longitude, latitude) for longitude, latitude in zip(nodes["x"], nodes["y"])],
        crs=None,
    )
    node_gdf = gpd.GeoDataFrame({"tsunami_zone": nodes["tsunami_zone"]}, geometry=node_geometry)
    for zone_name, color, size in (
        ("red", "#b71c1c", 7),
        ("yellow", "#f9a825", 7),
        ("safe", "#424242", 5),
    ):
        subset = node_gdf.loc[node_gdf["tsunami_zone"] == zone_name]
        subset.plot(ax=ax, color=color, markersize=size, alpha=0.65)

    ax.set_title("Honolulu network nodes by tsunami zone")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.15)
    ax.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=color,
                       markersize=8, label=label)
            for label, color in (
                ("Red: Tsunami Evacuation Zone", "#b71c1c"),
                ("Yellow: Extreme Tsunami Evacuation Zone", "#f9a825"),
                ("Safe", "#424242"),
            )
        ],
        loc="lower left",
    )
    bounds = node_gdf.total_bounds  # minx, miny, maxx, maxy
    minx, miny, maxx, maxy = bounds

    x_padding = (maxx - minx) * 0.03
    y_padding = (maxy - miny) * 0.03

    ax.set_xlim(minx - x_padding, maxx + x_padding)
    ax.set_ylim(miny - y_padding, maxy + y_padding)
    fig.tight_layout()
    fig.savefig(output_map, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_network(result: pd.DataFrame, output_map: Path) -> None:
    """The same zones drawn on the network itself: nodes and edges coloured by zone.

    An edge takes the more dangerous zone of its two end nodes (red > yellow > safe).
    Left: whole network; right: zoom on the coast (all red and yellow nodes).
    """
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    G = nx.read_graphml(GRAPH_FILE)
    zone_of = dict(zip(result["osmid"], result["tsunami_zone"]))
    pos = {n: (d["x"], d["y"]) for n, d in G.nodes(data=True)}
    rank = {"safe": 0, "yellow": 1, "red": 2}

    def edge_zone(u, v):
        return max(zone_of[u], zone_of[v], key=rank.get)

    coast = [n for n in G if zone_of[n] != "safe"]
    xs, ys = [pos[n][0] for n in coast], [pos[n][1] for n in coast]
    pad = 0.004
    box = (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)

    fig, axes = plt.subplots(1, 2, figsize=(18, 8.5), gridspec_kw={"width_ratios": [1.1, 1]})
    for ax, node_size, zoom in ((axes[0], 4, False), (axes[1], 14, True)):
        # edges: safe first (bottom), then yellow, then red on top
        for zone in ("safe", "yellow", "red"):
            segs = [(pos[u], pos[v]) for u, v in G.edges() if edge_zone(u, v) == zone]
            width = 0.5 if zone == "safe" else 1.0
            ax.add_collection(LineCollection(segs, colors=ZONE_STYLE[zone], linewidths=width,
                                             alpha=0.6 if zone == "safe" else 0.9, zorder=1))
        for zone in ("safe", "yellow", "red"):
            pts = [pos[n] for n in G if zone_of[n] == zone]
            ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=node_size,
                       c=ZONE_STYLE[zone], edgecolors="white", linewidths=0.3, zorder=2)
        ax.set_aspect(1 / 0.93)   # Honolulu latitude ~21 deg
        ax.set_xticks([])
        ax.set_yticks([])
        if zoom:
            ax.set_xlim(box[0], box[1])
            ax.set_ylim(box[2], box[3])
        else:
            ax.autoscale()
            ax.add_patch(Rectangle((box[0], box[2]), box[1] - box[0], box[3] - box[2],
                                   fill=False, ec="black", lw=1.1, ls="--"))

    counts = result["tsunami_zone"].value_counts()
    total = len(result)
    handles = [Line2D([0], [0], marker="o", color=ZONE_STYLE[z], markerfacecolor=ZONE_STYLE[z],
                      markersize=7, lw=1.5,
                      label=f"{label} ({counts.get(z, 0)} nodes, {counts.get(z, 0) / total:.1%})")
               for z, label in (("red", "Red: tsunami evacuation zone (evacuate)"),
                                ("yellow", "Yellow: extreme tsunami zone (buffer)"),
                                ("safe", "Safe zone"))]
    axes[1].legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)
    axes[0].set_title(f"Whole network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges",
                      fontsize=12)
    axes[1].set_title("Zoom: coastal area", fontsize=12)
    fig.suptitle("Urban Honolulu road network by official tsunami zone", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output_map, dpi=200)
    plt.close(fig)


def main() -> None:
    if not ZONE_FILE.is_file():
        raise FileNotFoundError(
            f"Missing tsunami dataset: {ZONE_FILE}. Download it as GeoJSON first."
        )

    nodes = load_nodes()
    zones = gpd.read_file(ZONE_FILE)
    oahu_zones = zones.loc[zones["island"].eq("OAHU")].copy()

    result = classify_nodes(nodes, oahu_zones)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_MAP.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_CSV, index=False)

    result_with_coordinates = nodes.merge(result, on="osmid", validate="one_to_one")
    plot_zones(oahu_zones, result_with_coordinates, OUTPUT_MAP)
    plot_network(result, OUTPUT_NETWORK_MAP)

    counts = result["tsunami_zone"].value_counts()
    total = len(result)
    print(f"Nodes: {total}")
    for zone_name in ("red", "yellow", "safe"):
        count = int(counts.get(zone_name, 0))
        print(f"{zone_name}: {count} ({count / total:.1%})")
    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_MAP}")


if __name__ == "__main__":
    main()
