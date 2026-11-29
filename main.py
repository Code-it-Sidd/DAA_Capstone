import os
import sys

ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

from algorithms.sorting import load_parcels, merge_sort
from algorithms.knapsack import knapsack_dp, knapsack_greedy, format_dp_table
from algorithms.dijkstra import load_graph, path_to
from algorithms.tsp import metric_closure, nearest_neighbour, tour_length, two_opt, plan_all_trips

DEPOT = 0
CAPACITY = {"small": 30, "large": 60}


def main(name="small"):
    if name not in CAPACITY:
        raise SystemExit(f"Unknown dataset '{name}'. Choose 'small' or 'large'.")

    g = load_graph(os.path.join(ROOT, "data", f"{name}_graph.csv"),
                   os.path.join(ROOT, "data", f"{name}_coords.json"))
    parcels = load_parcels(os.path.join(ROOT, "data", f"{name}_parcels.csv"))
    cap = CAPACITY[name]

    print(f"=== DATASET {name}: {len(parcels)} parcels, {g.n} nodes, van capacity {cap} kg ===\n")

    print("--- PHASE 2a: Sorting (merge sort: earliest deadline, then highest priority) ---")
    srt = merge_sort(parcels)
    print(f"{'pid':>4} {'dest':>4} {'kg':>3} {'prio':>4} {'deadline':>8} {'value':>5}")
    for p in srt[:15]:
        print(f"{p.pid:>4} {p.dest:>4} {p.weight:>3} {p.priority:>4} {p.deadline:>8} {p.value:>5}")
    if len(srt) > 15:
        print(f"... ({len(srt) - 15} more)")

    print("\n--- PHASE 2b: DP knapsack for trip 1 ---")
    pool = srt[:15] if name == "small" else srt[:40]
    val, chosen, dp = knapsack_dp(pool, cap)
    gval, _ = knapsack_greedy(pool, cap)
    if name == "small":
        print(format_dp_table(pool, cap, dp, max_cols=16))
    print(f"\nDP optimal value = {val}, load = {sum(p.weight for p in chosen)}/{cap} kg, parcels = {[p.pid for p in chosen]}")
    print(f"Greedy (ratio) value = {gval}  -> DP gain: +{val - gval}")

    print("\n--- PHASE 3: Graph + Dijkstra + nearest-neighbour TSP (trip 1) ---")
    stops = sorted({p.dest for p in chosen} | {DEPOT})
    dist, prevs = metric_closure(g, stops)
    print("Dijkstra shortest paths from depot:")
    for s in stops[1:]:
        print(f"  D -> {s:>3}: {dist[DEPOT][s]:6.2f} km via {path_to(prevs[DEPOT], s)}")
    order = nearest_neighbour(DEPOT, stops, dist)
    L_nn = tour_length(order, dist)
    o2 = two_opt(order, dist); L2 = tour_length(o2, dist)
    pct = 100 * (L_nn - L2) / L_nn if L_nn > 0 else 0.0
    print(f"NN route : {order}  = {L_nn:.2f} km")
    print(f"+2-opt   : {o2}  = {L2:.2f} km  (improvement {pct:.1f}%)")

    print("\n--- FULL PLAN: all trips ---")
    trips, t = plan_all_trips(g, DEPOT, parcels, cap, cache_distances=True)
    total = 0.0
    for i, tr in enumerate(trips, 1):
        total += tr["length"]
        print(f"Trip {i}: parcels={[p.pid for p in tr['parcels']]} load={tr['load']}/{cap}kg value={tr['value']} "
              f"route={tr['order']} length={tr['length']:.1f} km")
    print(f"\n{len(trips)} trips, {sum(len(x['parcels']) for x in trips)}/{len(parcels)} parcels delivered, total distance {total:.1f} km")
    print("Time per stage (s): " + ", ".join(f"{k}={v:.5f}" for k, v in t.items()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "small")
