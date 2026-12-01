import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from algorithms.sorting import Parcel, merge_sort, heap_sort, quick_sort, key, make_parcels
from algorithms.knapsack import knapsack_dp, knapsack_greedy, knapsack_bruteforce
from algorithms.dijkstra import Graph, dijkstra, path_to, make_graph
from algorithms.tsp import metric_closure, nearest_neighbour, tour_length, two_opt, expand_path, plan_all_trips


class TestCourierPlanner(unittest.TestCase):
    def test_sorts(self):
        ps = make_parcels(200, 30, 1)
        ref = sorted(ps, key=key)
        self.assertEqual(merge_sort(ps), ref)
        self.assertEqual(heap_sort(ps), ref)
        self.assertEqual(quick_sort(ps), ref)
        self.assertEqual(merge_sort([]), [])
        self.assertEqual(heap_sort([]), [])
        self.assertEqual(quick_sort([]), [])

    def test_knapsack_matches_bruteforce(self):
        for s in range(15):
            ps = make_parcels(10, 20, s)
            v, ch, _ = knapsack_dp(ps, 20)
            self.assertEqual(v, knapsack_bruteforce(ps, 20))
            self.assertLessEqual(sum(p.weight for p in ch), 20)
            gv, gch = knapsack_greedy(ps, 20)
            self.assertLessEqual(gv, v)
            self.assertLessEqual(sum(p.weight for p in gch), 20)

    def test_knapsack_known_and_empty(self):
        ps = [Parcel(1, 1, 5, 5, 5), Parcel(2, 1, 4, 1, 20), Parcel(3, 1, 3, 1, 20)]
        v, ch, _ = knapsack_dp(ps, 8)
        self.assertEqual(v, 67)
        self.assertEqual({p.pid for p in ch}, {1, 3})
        self.assertEqual(knapsack_dp([], 10)[:2], (0, []))
        self.assertEqual(knapsack_dp(ps, 0)[:2], (0, []))

    def test_dijkstra_known(self):
        g = Graph()
        for i in range(4):
            g.add_node(i)
        g.add_edge(0, 1, 1); g.add_edge(1, 2, 2); g.add_edge(0, 2, 10); g.add_edge(2, 3, 1)
        d, p = dijkstra(g, 0)
        self.assertEqual(d[2], 3)
        self.assertEqual(path_to(p, 3), [0, 1, 2, 3])

    def test_tour_valid(self):
        g = make_graph(25, 3)
        stops = [0, 4, 9, 12, 20]
        d, prevs = metric_closure(g, stops)
        o = nearest_neighbour(0, stops, d)
        self.assertEqual(o[0], 0)
        self.assertEqual(o[-1], 0)
        self.assertEqual(sorted(o[:-1]), sorted(stops))
        self.assertLessEqual(tour_length(two_opt(o, d), d), tour_length(o, d) + 1e-9)
        walk = expand_path(o, prevs)
        self.assertEqual(walk[0], 0)
        self.assertEqual(walk[-1], 0)

    def test_all_parcels_delivered_once(self):
        g = make_graph(40, 2)
        ps = make_parcels(60, 40, 5)
        trips, _ = plan_all_trips(g, 0, ps, 30)
        trips_cached, _ = plan_all_trips(g, 0, ps, 30, cache_distances=True)
        ids = [p.pid for t in trips for p in t["parcels"]]
        self.assertEqual(sorted(ids), sorted(p.pid for p in ps))
        self.assertEqual([t["order"] for t in trips], [t["order"] for t in trips_cached])
        for t in trips:
            self.assertLessEqual(t["load"], 30)

    def test_overweight_parcel_skipped(self):
        g = make_graph(10, 1)
        ps = [Parcel(1, 2, 50, 5, 1.0), Parcel(2, 3, 10, 4, 2.0)]
        trips, _ = plan_all_trips(g, 0, ps, 20)
        self.assertEqual([p.pid for t in trips for p in t["parcels"]], [2])

    def test_dynamic_random_mode(self):
        import io
        from contextlib import redirect_stdout
        import main as app

        buf1, buf2 = io.StringIO(), io.StringIO()
        with redirect_stdout(buf1):
            t1, _ = app.main(["random", "--parcels", "16", "--nodes", "10", "--capacity", "30", "--seed", "101", "--improve"])
        with redirect_stdout(buf2):
            t2, _ = app.main(["random", "--parcels", "16", "--nodes", "10", "--capacity", "30", "--seed", "202", "--improve"])
        self.assertEqual(sorted(p.pid for t in t1 for p in t["parcels"]), list(range(1, 17)))
        self.assertEqual(sorted(p.pid for t in t2 for p in t["parcels"]), list(range(1, 17)))
        self.assertNotEqual([t["order"] for t in t1], [t["order"] for t in t2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
