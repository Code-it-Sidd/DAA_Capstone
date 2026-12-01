import argparse
import os
import random
import sys

ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

from algorithms.sorting import Parcel, load_parcels, make_parcels, merge_sort
from algorithms.knapsack import knapsack_dp, knapsack_greedy, format_dp_table
from algorithms.dijkstra import Graph, dijkstra, load_graph, make_graph, path_to
from algorithms.tsp import metric_closure, nearest_neighbour, tour_length, two_opt, plan_all_trips

CAPACITY = {"small": 30, "large": 60}


def ask_int(prompt, default, minimum=1):
    while True:
        try:
            raw = input(f"{prompt} [{default}]: ").strip()
        except EOFError:
            return default
        if not raw:
            return default
        try:
            val = int(raw)
            if val >= minimum:
                return val
        except ValueError:
            pass
        print(f"Enter an integer >= {minimum}.")


def ask_yes_no(prompt, default=False):
    tag = "Y/n" if default else "y/N"
    try:
        raw = input(f"{prompt} ({tag}): ").strip().lower()
    except EOFError:
        return default
    if not raw:
        return default
    return raw in ("y", "yes")


def build_custom_inputs():
    n_nodes = ask_int("Number of locations including depot 0", 6, minimum=2)
    depot = ask_int(f"Depot node id (0..{n_nodes - 1})", 0, minimum=0)
    if depot >= n_nodes:
        depot = 0

    if ask_yes_no("Auto-generate connected road network?", default=True):
        seed = random.SystemRandom().randint(1, 99999)
        g = make_graph(n_nodes, seed=seed)
        print(f"Generated connected graph with {n_nodes} nodes (seed={seed}).")
    else:
        g = Graph()
        for i in range(n_nodes):
            g.add_node(i, (i * 5.0, (i % 3) * 5.0))
        print(f"Enter road edges as: u v km (nodes 0..{n_nodes - 1}, blank line when done):")
        while True:
            try:
                line = input("  edge> ").strip()
            except EOFError:
                line = ""
            if not line:
                dists, _ = dijkstra(g, depot)
                missing = [v for v, d in dists.items() if d == float("inf")]
                if not missing:
                    break
                print(f"  Nodes not connected to depot {depot}: {missing}. Add edges to connect them.")
                continue
            parts = line.split()
            if len(parts) != 3:
                print("  Format: u v km")
                continue
            try:
                u, v, km = int(parts[0]), int(parts[1]), float(parts[2])
                if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v and km > 0:
                    g.add_edge(u, v, km)
                else:
                    print("  Invalid node index or non-positive distance.")
            except ValueError:
                print("  Invalid numbers.")

    cap = ask_int("Van capacity (kg)", 25, minimum=1)
    n_parcels = ask_int("Number of parcels", 6, minimum=1)
    print(f"Enter each parcel as: dest(1..{n_nodes - 1}) weight_kg priority(1-5) deadline_h")
    parcels = []
    for pid in range(1, n_parcels + 1):
        while True:
            raw = input(f"  Parcel {pid}> ").strip()
            parts = raw.split()
            if len(parts) != 4:
                print("  Format: dest weight_kg priority deadline_h")
                continue
            try:
                dest, wt, prio, dl = int(parts[0]), int(parts[1]), int(parts[2]), float(parts[3])
                if 0 <= dest < n_nodes and dest != depot and wt >= 1 and 1 <= prio <= 5 and dl > 0:
                    parcels.append(Parcel(pid, dest, wt, prio, dl))
                    break
                print("  Check ranges: dest != depot, weight >= 1, priority 1..5, deadline > 0.")
            except ValueError:
                print("  Invalid values.")
    return g, parcels, cap, depot


def run_planner(g, parcels, cap, depot=0, label="dynamic", improve=False, window=40):
    print(f"=== DATASET {label}: {len(parcels)} parcels, {g.n} nodes, van capacity {cap} kg, depot {depot} ===\n")

    print("--- PHASE 2a: Sorting (merge sort: earliest deadline, then highest priority) ---")
    srt = merge_sort(parcels)
    print(f"{'pid':>4} {'dest':>4} {'kg':>3} {'prio':>4} {'deadline':>8} {'value':>5}")
    for p in srt[:15]:
        print(f"{p.pid:>4} {p.dest:>4} {p.weight:>3} {p.priority:>4} {p.deadline:>8} {p.value:>5}")
    if len(srt) > 15:
        print(f"... ({len(srt) - 15} more)")

    print("\n--- PHASE 2b: DP knapsack for trip 1 ---")
    pool = srt[:15] if len(srt) <= 15 else srt[:window]
    val, chosen, dp = knapsack_dp(pool, cap)
    gval, _ = knapsack_greedy(pool, cap)
    if len(pool) <= 20 and cap <= 50:
        print(format_dp_table(pool, cap, dp, max_cols=16))
    print(f"\nDP optimal value = {val}, load = {sum(p.weight for p in chosen)}/{cap} kg, parcels = {[p.pid for p in chosen]}")
    print(f"Greedy (ratio) value = {gval}  -> DP gain: +{val - gval}")

    if chosen:
        print("\n--- PHASE 3: Graph + Dijkstra + nearest-neighbour TSP (trip 1) ---")
        stops = sorted({p.dest for p in chosen} | {depot})
        dist, prevs = metric_closure(g, stops)
        print("Dijkstra shortest paths from depot:")
        for s in stops:
            if s != depot:
                print(f"  D -> {s:>3}: {dist[depot][s]:6.2f} km via {path_to(prevs[depot], s)}")
        order = nearest_neighbour(depot, stops, dist)
        L_nn = tour_length(order, dist)
        o2 = two_opt(order, dist)
        L2 = tour_length(o2, dist)
        pct = 100 * (L_nn - L2) / L_nn if L_nn > 0 else 0.0
        print(f"NN route : {order}  = {L_nn:.2f} km")
        print(f"+2-opt   : {o2}  = {L2:.2f} km  (improvement {pct:.1f}%)")
    else:
        print("\nNo parcel in candidate pool fits van capacity.")

    print("\n--- FULL PLAN: all trips ---")
    trips, t = plan_all_trips(g, depot, parcels, cap, improve=improve, window=window, cache_distances=True)
    total = 0.0
    for i, tr in enumerate(trips, 1):
        total += tr["length"]
        print(f"Trip {i}: parcels={[p.pid for p in tr['parcels']]} load={tr['load']}/{cap}kg value={tr['value']} "
              f"route={tr['order']} length={tr['length']:.1f} km")
    delivered = sum(len(x["parcels"]) for x in trips)
    print(f"\n{len(trips)} trips, {delivered}/{len(parcels)} parcels delivered, total distance {total:.1f} km")
    print("Time per stage (s): " + ", ".join(f"{k}={v:.5f}" for k, v in t.items()))
    return trips, t


def interactive_menu():
    print("=== INTELLIGENT COURIER PLANNER ===")
    print("1. Dynamic random dataset (new parcels & graph)")
    print("2. Custom user input (enter parcels & road graph)")
    print("3. Sample small dataset (15 parcels, 12 nodes)")
    print("4. Sample large dataset (150 parcels, 80 nodes)")
    try:
        choice = input("Select mode [1]: ").strip() or "1"
    except EOFError:
        choice = "1"

    if choice == "2":
        g, parcels, cap, depot = build_custom_inputs()
        improve = ask_yes_no("Apply 2-opt tour improvement?", default=True)
        run_planner(g, parcels, cap, depot=depot, label="custom", improve=improve)
    elif choice == "3":
        g = load_graph(os.path.join(ROOT, "data", "small_graph.csv"),
                       os.path.join(ROOT, "data", "small_coords.json"))
        parcels = load_parcels(os.path.join(ROOT, "data", "small_parcels.csv"))
        run_planner(g, parcels, CAPACITY["small"], label="small")
    elif choice == "4":
        g = load_graph(os.path.join(ROOT, "data", "large_graph.csv"),
                       os.path.join(ROOT, "data", "large_coords.json"))
        parcels = load_parcels(os.path.join(ROOT, "data", "large_parcels.csv"))
        run_planner(g, parcels, CAPACITY["large"], label="large")
    else:
        n_parcels = ask_int("Number of parcels", 20, minimum=1)
        n_nodes = ask_int("Number of graph nodes", 15, minimum=2)
        cap = ask_int("Van capacity (kg)", 35, minimum=1)
        improve = ask_yes_no("Apply 2-opt tour improvement?", default=True)
        seed = random.SystemRandom().randint(1, 99999)
        g = make_graph(n_nodes, seed=seed)
        parcels = make_parcels(n_parcels, n_nodes, seed=seed + 1)
        run_planner(g, parcels, cap, label=f"random(seed={seed})", improve=improve)


def parse_args(argv):
    p = argparse.ArgumentParser(description="Dynamic Intelligent Courier Planner")
    p.add_argument("mode", nargs="?", choices=["small", "large", "random", "custom"],
                   help="Preset or dynamic mode; omit for interactive menu")
    p.add_argument("--parcels", type=int, default=20)
    p.add_argument("--nodes", type=int, default=15)
    p.add_argument("--capacity", type=int, default=None)
    p.add_argument("--depot", type=int, default=0)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--window", type=int, default=40)
    p.add_argument("--improve", action="store_true")
    p.add_argument("--parcels-csv", default=None)
    p.add_argument("--graph-csv", default=None)
    p.add_argument("--coords-json", default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.parcels_csv and args.graph_csv:
        g = load_graph(args.graph_csv, args.coords_json)
        parcels = load_parcels(args.parcels_csv)
        cap = args.capacity if args.capacity is not None else 35
        return run_planner(g, parcels, cap, depot=args.depot, label="csv",
                           improve=args.improve, window=args.window)

    if args.mode is None:
        return interactive_menu()

    if args.mode in ("small", "large"):
        g = load_graph(os.path.join(ROOT, "data", f"{args.mode}_graph.csv"),
                       os.path.join(ROOT, "data", f"{args.mode}_coords.json"))
        parcels = load_parcels(os.path.join(ROOT, "data", f"{args.mode}_parcels.csv"))
        cap = args.capacity if args.capacity is not None else CAPACITY[args.mode]
        return run_planner(g, parcels, cap, depot=args.depot, label=args.mode,
                           improve=args.improve, window=args.window)

    if args.mode == "custom":
        g, parcels, cap, depot = build_custom_inputs()
        return run_planner(g, parcels, cap, depot=depot, label="custom",
                           improve=args.improve, window=args.window)

    seed = args.seed if args.seed is not None else random.SystemRandom().randint(1, 99999)
    cap = args.capacity if args.capacity is not None else 35
    g = make_graph(args.nodes, seed=seed)
    parcels = make_parcels(args.parcels, args.nodes, seed=seed + 1)
    return run_planner(g, parcels, cap, depot=args.depot, label=f"random(seed={seed})",
                       improve=args.improve, window=args.window)


if __name__ == "__main__":
    main()
