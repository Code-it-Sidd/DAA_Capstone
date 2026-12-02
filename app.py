import json
import os
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

from algorithms.sorting import Parcel, load_parcels, make_parcels, merge_sort
from algorithms.knapsack import knapsack_dp, knapsack_greedy
from algorithms.dijkstra import load_graph, make_graph, path_to
from algorithms.tsp import metric_closure, nearest_neighbour, tour_length, two_opt, plan_all_trips


def build_plan(payload):
    mode = payload.get("mode", "small")
    improve = bool(payload.get("improve", False))
    depot = int(payload.get("depot", 0))

    if mode == "small":
        g = load_graph(os.path.join(ROOT, "data", "small_graph.csv"),
                       os.path.join(ROOT, "data", "small_coords.json"))
        parcels = load_parcels(os.path.join(ROOT, "data", "small_parcels.csv"))
        cap = int(payload.get("capacity") or 30)
        seed = None
    elif mode == "large":
        g = load_graph(os.path.join(ROOT, "data", "large_graph.csv"),
                       os.path.join(ROOT, "data", "large_coords.json"))
        parcels = load_parcels(os.path.join(ROOT, "data", "large_parcels.csv"))
        cap = int(payload.get("capacity") or 60)
        seed = None
    elif mode == "custom":
        n_nodes = max(2, int(payload.get("nodes") or 8))
        cap = max(1, int(payload.get("capacity") or 25))
        seed = int(payload.get("seed") or random.SystemRandom().randint(1, 99999))
        g = make_graph(n_nodes, seed=seed)
        raw_parcels = payload.get("parcels") or []
        parcels = []
        for idx, item in enumerate(raw_parcels, 1):
            dest = max(1, min(n_nodes - 1, int(item["dest"])))
            if dest == depot:
                dest = 1 if depot != 1 else 0
            parcels.append(Parcel(
                pid=int(item.get("pid", idx)),
                dest=dest,
                weight=max(1, int(item["weight"])),
                priority=max(1, min(5, int(item["priority"]))),
                deadline=max(0.5, float(item["deadline"])),
            ))
        if not parcels:
            parcels = make_parcels(8, n_nodes, seed=seed + 1)
    else:
        n_parcels = max(1, int(payload.get("parcels") or 18))
        n_nodes = max(3, int(payload.get("nodes") or 12))
        cap = max(1, int(payload.get("capacity") or 35))
        seed = int(payload["seed"]) if payload.get("seed") else random.SystemRandom().randint(1, 99999)
        g = make_graph(n_nodes, seed=seed)
        parcels = make_parcels(n_parcels, n_nodes, seed=seed + 1)

    sorted_parcels = merge_sort(parcels)
    trips, timings = plan_all_trips(g, depot, parcels, cap, improve=improve, cache_distances=True)

    parcel_trip = {}
    for ti, tr in enumerate(trips, 1):
        for p in tr["parcels"]:
            parcel_trip[p.pid] = ti

    pool = sorted_parcels[:15] if len(sorted_parcels) <= 15 else sorted_parcels[:40]
    dp_val, dp_chosen, _ = knapsack_dp(pool, cap)
    greedy_val, _ = knapsack_greedy(pool, cap)

    trip_list = []
    for ti, tr in enumerate(trips, 1):
        stops = sorted({p.dest for p in tr["parcels"]} | {depot})
        dist, prevs = metric_closure(g, stops)
        nn_order = nearest_neighbour(depot, stops, dist)
        nn_len = tour_length(nn_order, dist)
        opt2_order = two_opt(nn_order, dist)
        opt2_len = tour_length(opt2_order, dist)

        shortest_paths = []
        for s in stops:
            if s != depot:
                shortest_paths.append({
                    "from": depot,
                    "to": s,
                    "distance_km": round(dist[depot][s], 2),
                    "path": path_to(prevs[depot], s),
                })

        trip_list.append({
            "trip_no": ti,
            "parcel_ids": [p.pid for p in tr["parcels"]],
            "load_kg": tr["load"],
            "capacity_kg": cap,
            "value": tr["value"],
            "order": tr["order"],
            "walk": tr["walk"],
            "length_km": round(tr["length"], 2),
            "nn_length_km": round(nn_len, 2),
            "two_opt_length_km": round(opt2_len, 2),
            "shortest_paths": shortest_paths,
        })

    edges = []
    seen = set()
    for u in g.adj:
        for v, w in g.adj[u]:
            e = (min(u, v), max(u, v))
            if e not in seen:
                seen.add(e)
                edges.append({"u": e[0], "v": e[1], "km": w})

    return {
        "mode": mode,
        "seed": seed,
        "depot": depot,
        "capacity_kg": cap,
        "node_count": g.n,
        "parcel_count": len(parcels),
        "delivered_count": sum(len(tr["parcel_ids"]) for tr in trip_list),
        "total_distance_km": round(sum(tr["length_km"] for tr in trip_list), 2),
        "dp_trip1_value": dp_val,
        "greedy_trip1_value": greedy_val,
        "dp_trip1_parcels": [p.pid for p in dp_chosen],
        "timings_ms": {k: round(v * 1000, 3) for k, v in timings.items()},
        "parcels": [
            {
                "pid": p.pid,
                "dest": p.dest,
                "weight": p.weight,
                "priority": p.priority,
                "deadline": p.deadline,
                "value": p.value,
                "trip": parcel_trip.get(p.pid),
            }
            for p in sorted_parcels
        ],
        "trips": trip_list,
        "graph": {
            "nodes": [{"id": n, "x": round(xy[0], 2), "y": round(xy[1], 2)} for n, xy in sorted(g.pos.items())],
            "edges": edges,
        },
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, ctype, body):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(ROOT, "index.html"), "rb") as f:
                self._send(200, "text/html; charset=utf-8", f.read())
            return
        if self.path == "/api/health":
            self._send(200, "application/json", json.dumps({"status": "ok"}))
            return
        self._send(404, "text/plain", "Not Found")

    def do_POST(self):
        if self.path != "/api/plan":
            self._send(404, "text/plain", "Not Found")
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
            result = build_plan(payload)
            self._send(200, "application/json", json.dumps(result))
        except Exception as exc:
            self._send(400, "application/json", json.dumps({"error": str(exc)}))


def run(host="127.0.0.1", port=8000):
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Courier Planner demo running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run(port=port)
