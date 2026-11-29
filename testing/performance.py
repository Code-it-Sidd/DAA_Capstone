import csv
import os
import random
import statistics
import sys
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)

from algorithms.sorting import merge_sort, heap_sort, quick_sort, key, load_parcels, make_parcels
from algorithms.knapsack import knapsack_dp, knapsack_greedy, knapsack_bruteforce
from algorithms.dijkstra import dijkstra, load_graph, make_graph
from algorithms.tsp import metric_closure, nearest_neighbour, tour_length, two_opt, brute_force_tour, plan_all_trips


def timeit(fn, reps=3):
    best = float("inf")
    for _ in range(reps):
        s = time.perf_counter(); fn(); best = min(best, time.perf_counter() - s)
    return best


def main():
    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)

    print("== CORRECTNESS EVIDENCE ==")
    ok_sort = True
    for seed in range(20):
        ps = make_parcels(300, 50, seed)
        ref = sorted(ps, key=key)
        ok_sort &= merge_sort(ps) == ref and heap_sort(ps) == ref and quick_sort(ps) == ref
    print(f"Sorting: merge/heap/quick == Python sorted on 20 random inputs of 300 parcels: {ok_sort}")

    ok_kn, gaps = True, []
    for seed in range(30):
        ps = make_parcels(12, 20, seed); cap = 25
        v, ch, _ = knapsack_dp(ps, cap)
        ok_kn &= v == knapsack_bruteforce(ps, cap) and sum(p.weight for p in ch) <= cap and sum(p.value for p in ch) == v
        gaps.append(100 * (v - knapsack_greedy(ps, cap)[0]) / v)
    print(f"Knapsack DP == brute force on 30 random cases (12 parcels, 25 kg): {ok_kn}")
    print(f"Greedy-ratio shortfall vs DP optimum: mean {statistics.mean(gaps):.1f}%, max {max(gaps):.1f}%")

    ratios, ratios2 = [], []
    for seed in range(20):
        g = make_graph(30, seed); rnd = random.Random(seed)
        stops = [0] + rnd.sample(range(1, 30), 7)
        dist, _ = metric_closure(g, stops)
        nn = nearest_neighbour(0, stops, dist); L = tour_length(nn, dist)
        opt = brute_force_tour(0, stops, dist)[1]
        ratios.append(L / opt); ratios2.append(tour_length(two_opt(nn, dist), dist) / opt)
    print(f"TSP (8 stops, 20 graphs): NN/optimal mean {statistics.mean(ratios):.3f}, worst {max(ratios):.3f}; "
          f"NN+2opt/optimal mean {statistics.mean(ratios2):.3f}, worst {max(ratios2):.3f}")

    print("\n== RUNTIME ==")
    sizes = [200, 500, 1000, 2000, 5000, 10000]
    st = {"merge sort": [], "heap sort": [], "quick sort": [], "Python sorted (Timsort)": []}
    for n in sizes:
        ps = make_parcels(n, 100, 3)
        st["merge sort"].append(timeit(lambda ps=ps: merge_sort(ps)))
        st["heap sort"].append(timeit(lambda ps=ps: heap_sort(ps)))
        st["quick sort"].append(timeit(lambda ps=ps: quick_sort(ps)))
        st["Python sorted (Timsort)"].append(timeit(lambda ps=ps: sorted(ps, key=key)))
    print("Sorting (ms):")
    print("  n      " + "  ".join(f"{k:>24}" for k in st))
    for i, n in enumerate(sizes):
        print(f"  {n:<6} " + "  ".join(f"{st[k][i]*1000:24.2f}" for k in st))

    kn_n = [20, 40, 80, 160]; kn_w = [30, 60, 120]
    kn_inputs = {n: make_parcels(n, 50, 5) for n in kn_n}
    kt = {W: [timeit(lambda ps=kn_inputs[n], W=W: knapsack_dp(ps, W), 3) for n in kn_n] for W in kn_w}
    gt = [timeit(lambda ps=kn_inputs[n]: knapsack_greedy(ps, 60), 3) for n in kn_n]
    print("\nKnapsack DP (ms) by #parcels n and capacity W:")
    for W in kn_w:
        print(f"  W={W:<4}" + "  ".join(f"n={n}:{t*1000:8.2f}" for n, t in zip(kn_n, kt[W])))
    print("  greedy W=60 " + "  ".join(f"n={n}:{t*1000:8.2f}" for n, t in zip(kn_n, gt)))

    vs = [50, 100, 200, 400, 800, 1600]
    dj, nnt, tw = [], [], []
    for V in vs:
        g = make_graph(V, 1)
        dj.append(timeit(lambda g=g: dijkstra(g, 0)))
        stops = [0] + random.Random(1).sample(range(1, V), 25)
        d, _ = metric_closure(g, stops)
        nnt.append(timeit(lambda stops=stops, d=d: nearest_neighbour(0, stops, d)))
        o = nearest_neighbour(0, stops, d)
        tw.append(timeit(lambda o=o, d=d: two_opt(o, d), 1))
    print("\nGraph (ms) with 25 stops:")
    print("  V      dijkstra(1 src)  NN tour  2-opt")
    for i, V in enumerate(vs):
        print(f"  {V:<6} {dj[i]*1000:14.3f} {nnt[i]*1000:9.3f} {tw[i]*1000:8.3f}")

    ks = [5, 6, 7, 8, 9]; bf, nn_k = [], []
    g = make_graph(60, 2)
    for k in ks:
        stops = list(range(k + 1)); d, _ = metric_closure(g, stops)
        bf.append(timeit(lambda stops=stops, d=d: brute_force_tour(0, stops, d), 1))
        nn_k.append(timeit(lambda stops=stops, d=d: nearest_neighbour(0, stops, d)))
    print("\nTSP exact (brute force) vs NN (ms):")
    for k, a, b in zip(ks, bf, nn_k):
        print(f"  {k} stops: brute {a*1000:9.2f}   NN {b*1000:7.3f}")

    print("\n== END-TO-END PIPELINE (stage totals) ==")
    stage = {}
    for name, cap in [("small", 30), ("large", 60)]:
        g = load_graph(os.path.join(ROOT, "data", f"{name}_graph.csv"),
                       os.path.join(ROOT, "data", f"{name}_coords.json"))
        ps = load_parcels(os.path.join(ROOT, "data", f"{name}_parcels.csv"))
        trips, t = plan_all_trips(g, 0, ps, cap)
        stage[name] = t
        print(f"{name:6s}: {len(ps)} parcels -> {len(trips)} trips, {sum(x['length'] for x in trips):.1f} km | "
              + ", ".join(f"{k}={v*1000:.2f}ms" for k, v in t.items()))

    g_lg = load_graph(os.path.join(ROOT, "data", "large_graph.csv"),
                      os.path.join(ROOT, "data", "large_coords.json"))
    ps_lg = load_parcels(os.path.join(ROOT, "data", "large_parcels.csv"))
    tr1, _ = plan_all_trips(g_lg, 0, ps_lg, 60)
    tr2, t2 = plan_all_trips(g_lg, 0, ps_lg, 60, improve=True)
    _, tc = plan_all_trips(g_lg, 0, ps_lg, 60, cache_distances=True)
    a, b = sum(x["length"] for x in tr1), sum(x["length"] for x in tr2)
    print(f"large + 2-opt: route stage {t2['route']*1000:.2f} ms (vs {stage['large']['route']*1000:.2f} ms)")
    print(f"large + Dijkstra cache: route stage {tc['route']*1000:.2f} ms (vs {stage['large']['route']*1000:.2f} ms)")
    print(f"large total distance: NN {a:.1f} km, NN+2-opt {b:.1f} km ({100*(a-b)/a:.1f}% shorter)")

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.8))
    for k, v in st.items():
        ax[0, 0].plot(sizes, [x * 1000 for x in v], marker="o", label=k)
    ax[0, 0].set(title="Sorting runtime", xlabel="parcels (n)", ylabel="ms"); ax[0, 0].legend(fontsize=8)

    for W in kn_w:
        ax[0, 1].plot(kn_n, [x * 1000 for x in kt[W]], marker="o", label=f"DP W={W} kg")
    ax[0, 1].plot(kn_n, [x * 1000 for x in gt], marker="s", ls="--", color="k", label="greedy W=60")
    ax[0, 1].set(title="Knapsack DP O(nW) vs greedy", xlabel="parcels (n)", ylabel="ms"); ax[0, 1].legend(fontsize=8)

    ax[0, 2].plot(vs, [x * 1000 for x in dj], marker="o", label="Dijkstra (1 source)")
    ax[0, 2].plot(vs, [x * 1000 for x in nnt], marker="o", label="NN tour (25 stops)")
    ax[0, 2].plot(vs, [x * 1000 for x in tw], marker="o", label="2-opt (25 stops)")
    ax[0, 2].set(title="Graph algorithms", xlabel="graph nodes (V)", ylabel="ms"); ax[0, 2].legend(fontsize=8)

    ax[1, 0].plot(ks, [x * 1000 for x in bf], marker="o", label="brute force (exact)")
    ax[1, 0].plot(ks, [x * 1000 for x in nn_k], marker="o", label="nearest neighbour")
    ax[1, 0].set_yscale("log")
    ax[1, 0].set(title="Exact vs approximate TSP", xlabel="stops", ylabel="ms (log)"); ax[1, 0].legend(fontsize=8)

    names = ["sort", "knapsack", "route"]; x = range(3)
    ax[1, 1].bar([i - .2 for i in x], [stage["small"][n] * 1000 for n in names], .4, label="small (15 parcels)")
    ax[1, 1].bar([i + .2 for i in x], [stage["large"][n] * 1000 for n in names], .4, label="large (150 parcels)")
    ax[1, 1].set_xticks(list(x)); ax[1, 1].set_xticklabels(names)
    ax[1, 1].set(title="Pipeline stage time (all trips)", ylabel="ms"); ax[1, 1].legend(fontsize=8)

    opt_labels = ["NN baseline", "NN + cache", "NN + 2-opt"]
    opt_vals = [stage["large"]["route"] * 1000, tc["route"] * 1000, t2["route"] * 1000]
    ax[1, 2].bar(opt_labels, opt_vals, color=["#1f77b4", "#2ca02c", "#ff7f0e"])
    ax[1, 2].set(title="Large route stage optimizations", ylabel="ms")

    for row in ax:
        for a_ in row:
            a_.grid(alpha=0.3)

    chart_path = os.path.join(ROOT, "Results", "runtime_chart.png")
    csv_path = os.path.join(ROOT, "Results", "runtime_results.csv")
    fig.tight_layout(); fig.savefig(chart_path, dpi=140); plt.close(fig)

    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "param", "metric", "ms"])
        for i, n in enumerate(sizes):
            for k in st:
                w.writerow(["sorting", f"n={n}", k, round(st[k][i] * 1000, 4)])
        for W in kn_w:
            for i, n in enumerate(kn_n):
                w.writerow(["knapsack", f"n={n},W={W}", "DP", round(kt[W][i] * 1000, 4)])
        for i, n in enumerate(kn_n):
            w.writerow(["knapsack", f"n={n},W=60", "greedy", round(gt[i] * 1000, 4)])
        for i, V in enumerate(vs):
            w.writerow(["graph", f"V={V}", "dijkstra_1src", round(dj[i] * 1000, 4)])
            w.writerow(["graph", f"V={V}", "nn_tour_25", round(nnt[i] * 1000, 4)])
            w.writerow(["graph", f"V={V}", "two_opt_25", round(tw[i] * 1000, 4)])
        for k, a_t, b_t in zip(ks, bf, nn_k):
            w.writerow(["tsp", f"stops={k}", "brute_force", round(a_t * 1000, 4)])
            w.writerow(["tsp", f"stops={k}", "nearest_neighbour", round(b_t * 1000, 4)])
        for name in ["small", "large"]:
            for k in ["sort", "knapsack", "route"]:
                w.writerow(["pipeline", name, k, round(stage[name][k] * 1000, 4)])
        w.writerow(["pipeline", "large_cached", "route", round(tc["route"] * 1000, 4)])
        w.writerow(["pipeline", "large_2opt", "route", round(t2["route"] * 1000, 4)])

    print("\nSaved Results/runtime_chart.png and Results/runtime_results.csv")


if __name__ == "__main__":
    main()
