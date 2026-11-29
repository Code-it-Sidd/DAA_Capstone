import itertools
import time
from .dijkstra import dijkstra, path_to
from .knapsack import knapsack_dp
from .sorting import merge_sort

CANDIDATE_WINDOW = 40


def metric_closure(g, stops, cache=None):
    dist, prevs = {}, {}
    for s in stops:
        if cache is not None and s in cache:
            d, p = cache[s]
        else:
            d, p = dijkstra(g, s)
            if cache is not None:
                cache[s] = (d, p)
        dist[s] = d; prevs[s] = p
    return dist, prevs


def nearest_neighbour(depot, stops, dist):
    unvisited, order, cur = set(stops) - {depot}, [depot], depot
    while unvisited:
        nxt = min(unvisited, key=lambda s: (dist[cur][s], s))
        order.append(nxt); unvisited.remove(nxt); cur = nxt
    order.append(depot)
    return order


def tour_length(order, dist):
    return sum(dist[a][b] for a, b in zip(order, order[1:]))


def two_opt(order, dist):
    best, improved = order[:], True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                new = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                if tour_length(new, dist) < tour_length(best, dist) - 1e-9:
                    best, improved = new, True
    return best


def brute_force_tour(depot, stops, dist):
    others = [s for s in stops if s != depot]
    best, best_len = None, float("inf")
    for perm in itertools.permutations(others):
        order = [depot, *perm, depot]
        L = tour_length(order, dist)
        if L < best_len:
            best, best_len = order, L
    return best, best_len


def expand_path(order, prevs):
    full = [order[0]]
    for a, b in zip(order, order[1:]):
        full.extend(path_to(prevs[a], b)[1:])
    return full


def plan_route(g, depot, parcels, improve=False, cache=None):
    stops = sorted({p.dest for p in parcels} | {depot})
    dist, prevs = metric_closure(g, stops, cache=cache)
    order = nearest_neighbour(depot, stops, dist)
    if improve:
        order = two_opt(order, dist)
    return order, tour_length(order, dist), expand_path(order, prevs), dist


def plan_all_trips(g, depot, parcels, capacity, improve=False, window=CANDIDATE_WINDOW, cache_distances=False):
    remaining, trips = list(parcels), []
    t = {"sort": 0.0, "knapsack": 0.0, "route": 0.0}
    cache = {} if cache_distances else None
    while remaining:
        s = time.perf_counter(); ordered = merge_sort(remaining); t["sort"] += time.perf_counter() - s
        pool = ordered[:window]
        s = time.perf_counter(); val, chosen, dp = knapsack_dp(pool, capacity); t["knapsack"] += time.perf_counter() - s
        if not chosen:
            remaining = [p for p in remaining if p.weight <= capacity]
            continue
        s = time.perf_counter(); order, length, walk, _ = plan_route(g, depot, chosen, improve, cache=cache); t["route"] += time.perf_counter() - s
        trips.append(dict(parcels=chosen, value=val, load=sum(p.weight for p in chosen),
                          order=order, length=length, walk=walk, pool=pool, dp=dp))
        ids = {p.pid for p in chosen}
        remaining = [p for p in remaining if p.pid not in ids]
    return trips, t
