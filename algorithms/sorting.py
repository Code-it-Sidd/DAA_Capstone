import csv
import heapq
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Parcel:
    pid: int
    dest: int
    weight: int
    priority: int
    deadline: float

    @property
    def value(self) -> int:
        urgency = max(0, 12 - int(self.deadline))
        return self.priority * 10 + urgency


def key(p):
    return (p.deadline, -p.priority, p.pid)


def load_parcels(csv_path):
    with open(csv_path) as f:
        return [
            Parcel(int(r["pid"]), int(r["dest"]), int(r["weight_kg"]),
                   int(r["priority"]), float(r["deadline_h"]))
            for r in csv.DictReader(f)
        ]


def make_parcels(n, n_nodes, seed=2):
    rnd = random.Random(seed)
    return [
        Parcel(i + 1, rnd.randrange(1, n_nodes), rnd.randint(1, 12),
               rnd.randint(1, 5), round(rnd.uniform(1, 24), 1))
        for i in range(n)
    ]


def merge_sort(items, k=key):
    if len(items) <= 1:
        return list(items)
    mid = len(items) // 2
    left, right = merge_sort(items[:mid], k), merge_sort(items[mid:], k)
    out, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if k(left[i]) <= k(right[j]):
            out.append(left[i]); i += 1
        else:
            out.append(right[j]); j += 1
    out.extend(left[i:]); out.extend(right[j:])
    return out


def heap_sort(items, k=key):
    h = [(k(x), i, x) for i, x in enumerate(items)]
    heapq.heapify(h)
    return [heapq.heappop(h)[2] for _ in range(len(h))]


def quick_sort(items, k=key):
    a = list(items)

    def qs(lo, hi):
        while lo < hi:
            mid = (lo + hi) // 2
            pv = sorted([k(a[lo]), k(a[mid]), k(a[hi])])[1]
            i, j = lo, hi
            while i <= j:
                while k(a[i]) < pv: i += 1
                while k(a[j]) > pv: j -= 1
                if i <= j:
                    a[i], a[j] = a[j], a[i]; i += 1; j -= 1
            if j - lo < hi - i:
                qs(lo, j); lo = i
            else:
                qs(i, hi); hi = j

    qs(0, len(a) - 1)
    return a
