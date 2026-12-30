"""Competitive delivery-fee pricing: SwiftBite (A) vs ValueEats (B)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Environment
N, AOV, BETA, OTHER = 10_000, 350, 0.04, 10
ALPHA = np.array([1.6, 1.3])
COMM = np.array([0.22, 0.18])
RIDER = np.array([55, 50])
FIXED = np.array([150_000, 100_000])
FEES = np.arange(0, 61, 10)          # action space, same for both
n = len(FEES)
NAMES = ["SwiftBite", "ValueEats"]

def simulate(fa, fb, rng=None, noise=0.05):
    """Return orders, platform revenue and profit for one day."""
    fee = np.array([fa, fb])
    u = np.exp(ALPHA - BETA * fee)
    orders = N * u / (1 + u.sum())
    if rng is not None:               # random daily demand shock
        orders = orders * rng.normal(1, noise, 2).clip(0.8, 1.2)
    revenue = orders * (COMM * AOV + fee)
    profit = revenue - orders * (RIDER + OTHER) - FIXED
    return orders, revenue, profit

# Payoff matrix and static benchmarks
P = np.array([[simulate(a, b)[2] for b in FEES] for a in FEES])
nash = [(i, j) for i in range(n) for j in range(n)
        if P[i, j, 0] >= P[:, j, 0].max() and P[i, j, 1] >= P[i, :, 1].max()]
joint = np.unravel_index(P.sum(axis=2).argmax(), (n, n))

def train(seed, episodes=500_000, lr=0.1, gamma=0.95):
    """Two independent Q-learners. State = previous pair of fees."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((2, n * n, n))
    # start from the average discounted profit of each own action
    Q[0] += P[:, :, 0].mean(axis=1) / (1 - gamma)
    Q[1] += P[:, :, 1].mean(axis=0) / (1 - gamma)
    s = rng.integers(n * n)
    hist = np.zeros((episodes, 4))    # fee A, fee B, profit A, profit B
    explore = rng.random((episodes, 2))
    rand_a = rng.integers(n, size=(episodes, 2))
    shocks = rng.normal(1, 0.05, (episodes, 2)).clip(0.8, 1.2)
    margin = np.array([COMM * AOV + f - RIDER - OTHER for f in FEES])
    base = np.array([[simulate(a, b)[0] for b in FEES] for a in FEES])
    for t in range(episodes):
        eps = max(0.01, np.exp(-t / 80_000))
        a = [rand_a[t, k] if explore[t, k] < eps else int(Q[k, s].argmax())
             for k in range(2)]
        orders = base[a[0], a[1]] * shocks[t]
        r = orders * np.array([margin[a[0], 0], margin[a[1], 1]]) - FIXED
        s2 = a[0] * n + a[1]
        for k in range(2):
            Q[k, s, a[k]] += lr * (r[k] + gamma * Q[k, s2].max() - Q[k, s, a[k]])
        hist[t] = FEES[a[0]], FEES[a[1]], r[0], r[1]
        s = s2
    return Q, hist

def greedy_play(Q):
    """Evaluate learned policies with no exploration."""
    out = []
    for s0 in range(n * n):
        s = s0
        for t in range(200):
            i, j = int(Q[0, s].argmax()), int(Q[1, s].argmax())
            s = i * n + j
            if t >= 100:
                out.append((FEES[i], FEES[j], *P[i, j]))
    return np.array(out).mean(axis=0)

if __name__ == "__main__":
    print("Nash:", [(FEES[i], FEES[j], P[i, j].round()) for i, j in nash])
    print("Joint max:", FEES[joint[0]], FEES[joint[1]], P[joint].round())
    results, first = [], None
    for seed in range(10):
        Q, h = train(seed)
        if first is None:
            first = h
        results.append(greedy_play(Q))
        print("seed", seed, results[-1].round(), flush=True)
    R = np.array(results)
    print("mean", R.mean(0).round(1), "std", R.std(0).round(1))
    w = 5000
    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for c, lab in [(0, "fee"), (2, "profit")]:
        row = ax[c // 2]
        for k in range(2):
            row.plot(np.convolve(first[:, c + k], np.ones(w) / w, "valid"), label=NAMES[k])
        row.set_ylabel(f"Average {lab} (Rs)")
        row.legend()
    ax[1].set_xlabel("Training day (seed 0)")
    plt.tight_layout()
    plt.savefig("learning_curves.png", dpi=130)