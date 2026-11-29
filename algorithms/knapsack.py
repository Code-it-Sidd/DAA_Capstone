def knapsack_dp(parcels, capacity):
    if capacity <= 0 or not parcels:
        return 0, [], [[0]]
    n = len(parcels)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p = parcels[i - 1]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]
            if p.weight <= w:
                cand = dp[i - 1][w - p.weight] + p.value
                if cand > dp[i][w]:
                    dp[i][w] = cand
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            chosen.append(parcels[i - 1]); w -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


def knapsack_greedy(parcels, capacity):
    total, load, chosen = 0, 0, []
    for p in sorted(parcels, key=lambda p: -p.value / max(p.weight, 1e-9)):
        if load + p.weight <= capacity:
            chosen.append(p); load += p.weight; total += p.value
    return total, chosen


def knapsack_bruteforce(parcels, capacity):
    best = 0
    for mask in range(1 << len(parcels)):
        w = v = 0
        for i, p in enumerate(parcels):
            if mask >> i & 1:
                w += p.weight; v += p.value
        if w <= capacity and v > best:
            best = v
    return best


def format_dp_table(parcels, capacity, dp, max_cols=21):
    step = max(1, capacity // (max_cols - 1))
    cols = list(range(0, capacity + 1, step))
    lines = ["item\\cap " + " ".join(f"{c:4d}" for c in cols)]
    for i, row in enumerate(dp):
        label = "none" if i == 0 else f"P{parcels[i-1].pid}"
        lines.append(f"{label:8s} " + " ".join(f"{row[c]:4d}" for c in cols))
    return "\n".join(lines)
