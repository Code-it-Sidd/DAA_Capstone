# Technical Report: Intelligent Courier Planning System

Reference structure: [Madhav375/DAA-CAPSTONE](https://github.com/Madhav375/DAA-CAPSTONE).

---

## Project Layout & Execution

```text
courier_planner/
├── main.py                     # End-to-end demo (python main.py [small|large])
├── REPORT.md                   # Phase 1–5 design, analysis, and results
├── algorithms/
│   ├── sorting.py              # Parcel model, dataset loader, Merge/Heap/Quick Sort
│   ├── knapsack.py             # 0/1 Knapsack DP, Greedy baseline, Brute Force, DP table formatter
│   ├── dijkstra.py             # Weighted Graph, dataset loader, binary-heap Dijkstra
│   └── tsp.py                  # Metric closure (with caching), Nearest-Neighbour TSP, 2-opt, multi-trip planner
├── data/
│   ├── small_parcels.csv, small_graph.csv, small_coords.json
│   └── large_parcels.csv, large_graph.csv, large_coords.json
├── testing/
│   ├── test_cases.py           # Automated unit test suite
│   └── performance.py          # Correctness checks + runtime benchmarks
└── Results/
    ├── runtime_chart.png       # Combined runtime comparison charts
    └── runtime_results.csv     # Raw benchmark timings (ms)
```

### Execution Steps
```bash
python main.py small           # Full trace on small dataset (15 parcels, 12 nodes)
python main.py large           # Full trace on large dataset (150 parcels, 80 nodes)
python testing/test_cases.py   # Run all 7 unit tests
python testing/performance.py  # Run benchmarks and regenerate Results/
```

---

## Phase 1 – Courier Problem Design and Planning

### Problem Definition
Given one depot (node `0`), one delivery van with integer weight capacity $W$ kg, a connected undirected road network $G = (V, E)$ with non-negative edge lengths in kilometres, and $n$ indivisible parcels, the system partitions all deliverable parcels into capacity-feasible trips and orders each trip's stops to minimize total distance.

### Data Design
- **Parcel (`algorithms/sorting.py`)**: `pid`, `dest` (node ID), `weight` (int kg), `priority` (1–5), `deadline` (hours), and derived `value = priority * 10 + max(0, 12 - int(deadline))`.
- **Road Graph (`algorithms/dijkstra.py`)**: Adjacency list `adj[u] -> list[(v, km)]` loaded from `data/*_graph.csv` (`u,v,km`).

### Algorithm Selection & Integration
| Stage | Selected Algorithm | Complexity | Why It Fits |
|---|---|---|---|
| **Prioritization** | **Merge Sort** (vs. Heap Sort & Quick Sort) | $O(n \log n)$ worst-case | Stable, deterministic sort by `(deadline ↑, -priority, pid)` |
| **Box Filling** | **0/1 Knapsack DP** (vs. Greedy Ratio & Brute Force) | $O(n' W)$ | Parcels are indivisible and weights are small integers; DP guarantees optimal trip value |
| **Shortest Paths** | **Binary-Heap Dijkstra** | $O((V + E) \log V)$ | Road lengths are non-negative; builds exact shortest paths and predecessor trees |
| **Route Ordering** | **Nearest-Neighbour TSP** + optional **2-opt** | $O(k^2)$ for NN | Metric TSP is NP-hard; NN constructs fast tours on the Dijkstra distance matrix, and 2-opt removes crossings |

**Pipeline (`algorithms/tsp.py`)**: Sort remaining parcels with Merge Sort -> take top $N = 40$ urgent candidates (`N = 15` on small demo) -> select optimal trip load with 0/1 Knapsack DP -> compute stop-to-stop shortest paths via Dijkstra (with cross-trip caching) -> order stops with Nearest-Neighbour TSP -> remove delivered parcels and repeat.

---

## Phase 2 – Package Prioritization and Box Filling

- **Sorting (`algorithms/sorting.py`)**: On the small dataset (15 parcels), Merge Sort orders parcels earliest-deadline-first (`P14` at `1.7 h`, `P7` at `2.5 h`, `P15` at `3.5 h`), breaking ties by higher priority then `pid`.
- **Knapsack DP (`algorithms/knapsack.py`)**: On Trip 1 of the small dataset ($W = 30\text{ kg}$), the $16 \times 31$ DP table selects parcels `[7, 15, 11, 9, 8, 6, 12]`, achieving load `29/30 kg` and optimal value **280**.
- **Greedy vs. DP Validation**: Across 30 random instances (`12 parcels, 25 kg`), `knapsack_dp` matched exhaustive `knapsack_bruteforce` on **30/30 cases**, whereas `knapsack_greedy` fell short by **1.5% on average** and up to **10.2% worst-case**.

---

## Phase 3 – Route Maker and Graph Processing

- **Small Dataset (Trip 1)**:
  - Dijkstra shortest paths from Depot (`0`): e.g. `D -> 8: 50.92 km via [0, 2, 6, 8]`, `D -> 10: 33.34 km via [0, 1, 10]`.
  - Nearest-Neighbour route: `[0, 7, 5, 1, 10, 8, 0]` = **181.40 km** (2-opt improvement `0.0%`).
  - Full plan: **4 trips**, **15/15 parcels**, **604.7 km** total distance.
- **Large Dataset (150 parcels, 80 nodes, $W = 60\text{ kg}$)**:
  - Trip 1 NN route: `[0, 74, 73, 62, 17, 2, 26, 19, 27, 4, 41, 79, 25, 78, 0]` = **304.07 km** (refined by 2-opt to **266.42 km**, **12.4%** shorter).
  - Full plan: **17 trips**, **150/150 parcels**, **3563.9 km** with NN (**3377.0 km** with 2-opt, **5.2% shorter**).

---

## Phase 4 – Performance Testing and Optimization

**Evidence**: [`Results/runtime_chart.png`](Results/runtime_chart.png), [`Results/runtime_results.csv`](Results/runtime_results.csv).

![Runtime Comparison Chart](Results/runtime_chart.png)

### Correctness & Benchmark Highlights
- **Unit Tests (`testing/test_cases.py`)**: All **7** unit tests pass (`Ran 7 tests in 0.028s - OK`).
- **Sorting (`n = 200..10000`)**: At `n = 10,000`, Merge Sort takes **24.20 ms**, Quick Sort **19.84 ms**, Heap Sort (`heapq`) **7.59 ms**, and Python `sorted` (Timsort) **2.91 ms** (C-backed inner loops explain Timsort/Heap Sort's constant-factor edge).
- **Knapsack DP (`n = 20..160`, `W = 30..120`)**: Scales linearly in both $n$ and $W$ (at `n = 160`: **0.84 ms** at `W = 30`, **1.80 ms** at `W = 60`, **3.66 ms** at `W = 120`, vs **0.05 ms** for greedy at `W = 60`).
- **Dijkstra & TSP**: Single-source Dijkstra scales from **0.020 ms** (`V = 50`) to **1.035 ms** (`V = 1600`). Brute-force TSP explodes from **0.10 ms** (5 stops) to **342.71 ms** (9 stops), while NN stays at **0.003–0.006 ms** (mean **1.037×** optimal on 8 stops; **1.000×** optimal with 2-opt across 20 test graphs).
- **Implemented Optimizations (Large Dataset, 150 parcels)**:
  - **Cross-trip Dijkstra caching (`cache_distances=True`)**: Cuts the route stage from **5.46 ms** to **2.49 ms** (**54.4% faster**) with identical routes.
  - **2-opt local search (`improve=True`)**: Reduces total distance by **5.2%** (`3563.9 km` -> `3377.0 km`) for **2.06 ms** extra compute (`7.52 ms` vs `5.46 ms`).
- **Future Improvements**: Hard deadline-feasibility enforcement (so urgent heavy parcels like `P14` are never deferred past Trip 1), 2D weight+volume knapsack, multi-vehicle routing (VRP), and A\* / contraction hierarchies for city-scale road graphs.

---

## Phase 5 – Final Summary

Running `python main.py small` / `python main.py large`, `python testing/test_cases.py`, and `python testing/performance.py` reproduces all traces, correctness checks, and `Results/` charts/CSVs cleanly.
