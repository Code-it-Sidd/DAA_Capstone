import csv
import heapq
import json
import math
import random


class Graph:
    def __init__(self):
        self.adj = {}
        self.pos = {}

    def add_node(self, n, xy=(0, 0)):
        self.adj.setdefault(n, []); self.pos[n] = xy

    def add_edge(self, u, v, w):
        self.adj.setdefault(u, []).append((v, w))
        self.adj.setdefault(v, []).append((u, w))

    @property
    def n(self):
        return len(self.adj)


def load_graph(graph_csv, coords_json=None):
    g = Graph()
    if coords_json:
        with open(coords_json) as f:
            for k, v in json.load(f).items():
                g.add_node(int(k), tuple(v))
    with open(graph_csv) as f:
        for r in csv.DictReader(f):
            g.add_edge(int(r["u"]), int(r["v"]), float(r["km"]))
    return g


def make_graph(n_nodes, seed=1, extra=1.5):
    rnd = random.Random(seed)
    g = Graph()
    for i in range(n_nodes):
        g.add_node(i, (rnd.uniform(0, 50), rnd.uniform(0, 50)))
    d = lambda a, b: round(math.dist(g.pos[a], g.pos[b]) + 0.1, 2)
    for i in range(1, n_nodes):
        j = min(range(i), key=lambda k: math.dist(g.pos[i], g.pos[k]))
        g.add_edge(i, j, d(i, j))
    seen = {(min(u, v), max(u, v)) for u in g.adj for v, _ in g.adj[u]}
    for _ in range(int(n_nodes * extra)):
        u = rnd.randrange(n_nodes)
        v = min((k for k in range(n_nodes) if k != u),
                key=lambda k: math.dist(g.pos[u], g.pos[k]) + rnd.uniform(0, 12))
        e = (min(u, v), max(u, v))
        if e not in seen:
            seen.add(e); g.add_edge(u, v, d(u, v))
    return g


def dijkstra(g, src):
    dist = {v: math.inf for v in g.adj}
    prev = {v: None for v in g.adj}
    dist[src] = 0.0
    pq = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in g.adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v], prev[v] = nd, u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def path_to(prev, dst):
    path = []
    while dst is not None:
        path.append(dst); dst = prev[dst]
    return path[::-1]
