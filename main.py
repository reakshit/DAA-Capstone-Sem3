import argparse
import json
import math
from pathlib import Path
import random
import time

from algorithms import (
    dijkstra,
    get_path,
    knapsack_dp,
    knapsack_greedy,
    merge_sort,
    nearest_neighbor_tsp,
)

PRIORITY_NAMES = {1: "Express", 2: "High", 3: "Standard"}


def load_dataset(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    name = data.get("name", Path(filepath).stem)
    capacity = int(data["vehicle_capacity"])
    depot = data.get("depot", "Depot")

    graph = {depot: {}}
    coords = {}

    for node, xy in data.get("nodes", {}).items():
        graph[node] = {}
        if isinstance(xy, list) and len(xy) >= 2:
            coords[node] = (float(xy[0]), float(xy[1]))

    for u, v, weight in data.get("edges", []):
        w = float(weight)
        if w < 0:
            raise ValueError(f"Negative edge weight not allowed: ({u}, {v}) = {w}")
        graph.setdefault(u, {})[v] = w
        graph.setdefault(v, {})[u] = w

    parcels = list(data.get("parcels", []))
    return name, capacity, depot, graph, coords, parcels


def make_random_dataset(num_nodes=8, num_parcels=12, capacity=20, seed=42):
    rng = random.Random(seed)
    depot = "Depot"
    nodes = [depot] + [f"C{i}" for i in range(1, num_nodes)]
    graph = {n: {} for n in nodes}
    coords = {n: (round(rng.uniform(10, 90), 1), round(rng.uniform(10, 90), 1)) for n in nodes}

    def add_road(u, v):
        dist = math.hypot(coords[u][0] - coords[v][0], coords[u][1] - coords[v][1])
        w = round(max(1.0, dist / 7.0), 1)
        graph[u][v] = w
        graph[v][u] = w

    for i in range(1, num_nodes):
        add_road(nodes[rng.randrange(0, i)], nodes[i])

    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if nodes[j] not in graph[nodes[i]] and rng.random() < 0.30:
                add_road(nodes[i], nodes[j])

    parcels = []
    max_wt = max(2, min(8, capacity // 2))
    for i in range(1, num_parcels + 1):
        parcels.append(
            {
                "parcel_id": f"P{i:02d}",
                "destination": rng.choice(nodes[1:]),
                "weight": rng.randint(1, max_wt),
                "value": rng.randint(10, 55),
                "priority": rng.choice([1, 2, 3]),
                "deadline": rng.randrange(45, 241, 15),
                "description": "Random Item",
            }
        )

    name = f"Random_{num_nodes}N_{num_parcels}P"
    return name, capacity, depot, graph, coords, parcels


def run_planner(name, capacity, depot, graph, parcels):
    out = []
    out.append("=" * 82)
    out.append(f"MINI-COURIER PLANNER | {name} | Capacity: {capacity} kg | Depot: {depot}")
    out.append("=" * 82)

    start_all = time.perf_counter()

    depot_dist, depot_parent = dijkstra(graph, depot)
    routable = []
    for p in parcels:
        if math.isinf(depot_dist.get(p["destination"], float("inf"))):
            out.append(f"[Warning] Skipped unreachable parcel: {p['parcel_id']} -> {p['destination']}")
        else:
            routable.append(p)

    t0 = time.perf_counter()
    sorted_parcels = merge_sort(routable)
    sort_ms = (time.perf_counter() - t0) * 1000.0

    out.append("\n--- Phase 2A: Sorted Parcel Manifest (Merge Sort, O(n log n)) ---")
    out.append(f"{'ID':<5} {'Dest':<12} {'Priority':<12} {'Deadline':<9} {'Wt':>4} {'Val':>5} {'Val/Wt':>7}  Item")
    out.append("-" * 82)
    for p in sorted_parcels:
        prio_text = f"{p['priority']} ({PRIORITY_NAMES.get(p['priority'], 'Other')})"
        ratio = p["value"] / p["weight"]
        desc = p.get("description", "")
        out.append(
            f"{p['parcel_id']:<5} {p['destination']:<12} {prio_text:<12} "
            f"{p['deadline']:>4} min  {p['weight']:>4} {p['value']:>5} {ratio:>7.2f}  {desc}"
        )

    t0 = time.perf_counter()
    selected, rejected, total_wt, total_val, dp = knapsack_dp(sorted_parcels, capacity)
    dp_ms = (time.perf_counter() - t0) * 1000.0
    _, greedy_wt, greedy_val = knapsack_greedy(sorted_parcels, capacity)

    if len(sorted_parcels) <= 12 and capacity <= 20:
        out.append(f"\n--- Phase 2B: 0/1 Knapsack DP Table dp[i][w] ({len(sorted_parcels)} items x W={capacity}) ---")
        header = f"{'Item':<10} " + " ".join(f"{w:>3}" for w in range(capacity + 1))
        out.append(header)
        out.append("-" * len(header))
        for i in range(len(sorted_parcels) + 1):
            label = "0 (base)" if i == 0 else f"{i}:{sorted_parcels[i - 1]['parcel_id']}"
            row = " ".join(f"{dp[i][w]:>3}" for w in range(capacity + 1))
            out.append(f"{label:<10} {row}")

    out.append("\n--- Phase 2C: Packing Plan Result ---")
    out.append("Selected ({}): {}".format(len(selected), ", ".join(p["parcel_id"] for p in selected) or "None"))
    out.append("Deferred ({}): {}".format(len(rejected), ", ".join(p["parcel_id"] for p in rejected) or "None"))
    used_pct = (total_wt / capacity * 100.0) if capacity > 0 else 0.0
    out.append(f"Total Weight: {total_wt}/{capacity} kg ({used_pct:.1f}% full) | Total Value: {total_val}")
    out.append(f"Greedy Ratio Baseline: {greedy_wt} kg, value={greedy_val} (DP gain: {total_val - greedy_val:+d})")

    out.append("\n--- Phase 3A: Individual Shortest Paths from Depot (Dijkstra) ---")
    packed_dests = {p["destination"] for p in selected}
    out.append(f"{'Node':<13} {'Packed?':<8} {'Dist':>8}  Shortest Road Path")
    out.append("-" * 72)
    for node in sorted(graph):
        if node == depot:
            continue
        d = depot_dist[node]
        path = get_path(depot_parent, depot, node)
        dist_str = "INF" if math.isinf(d) else f"{d:.2f} km"
        tag = "YES" if node in packed_dests else "no"
        path_str = " -> ".join(path) if path else "Unreachable"
        out.append(f"{node:<13} {tag:<8} {dist_str:>8}  {path_str}")

    t0 = time.perf_counter()
    destinations = [p["destination"] for p in selected]
    visit_order, legs, full_route, total_dist = nearest_neighbor_tsp(graph, depot, destinations)
    route_ms = (time.perf_counter() - t0) * 1000.0

    out.append("\n--- Phase 3B: Delivery Route (Nearest-Neighbor TSP Approximation) ---")
    for idx, (u, v, leg_dist, via_path) in enumerate(legs, start=1):
        out.append(f"Leg {idx}: {u} -> {v} ({leg_dist:.2f} km) via [{' -> '.join(via_path)}]")
    out.append(f"Stop Visit Order: {' -> '.join(visit_order)}")
    out.append(f"Full Road Route:  {' -> '.join(full_route)}")
    out.append(f"Total Distance:   {total_dist:.2f} km")

    total_ms = (time.perf_counter() - start_all) * 1000.0
    out.append("\n--- Phase 4: Step Runtimes ---")
    out.append(
        f"Merge Sort: {sort_ms:.4f} ms | 0/1 Knapsack DP: {dp_ms:.4f} ms | "
        f"Dijkstra + NN-TSP: {route_ms:.4f} ms | Total: {total_ms:.4f} ms"
    )
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description="Mini-Courier Planner (DAA Capstone)")
    parser.add_argument("dataset", nargs="?", default="datasets/small_sample.json", help="Path to JSON dataset")
    parser.add_argument("--random", action="store_true", help="Generate a random unseen dataset")
    parser.add_argument("--nodes", type=int, default=8, help="Number of nodes for --random")
    parser.add_argument("--parcels", type=int, default=12, help="Number of parcels for --random")
    parser.add_argument("--capacity", type=int, default=None, help="Override vehicle capacity (kg)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --random")
    parser.add_argument("--save-trace", type=Path, default=None, help="Save output trace to a text file")
    args = parser.parse_args()

    if args.random:
        cap = args.capacity if args.capacity is not None else 20
        name, cap, depot, graph, _, parcels = make_random_dataset(
            args.nodes, args.parcels, cap, args.seed
        )
    else:
        path = Path(args.dataset)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        name, cap, depot, graph, _, parcels = load_dataset(path)
        if args.capacity is not None:
            cap = args.capacity

    report = run_planner(name, cap, depot, graph, parcels)
    print(report)

    if args.save_trace is not None:
        args.save_trace.parent.mkdir(parents=True, exist_ok=True)
        args.save_trace.write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved trace to {args.save_trace}")


if __name__ == "__main__":
    main()
