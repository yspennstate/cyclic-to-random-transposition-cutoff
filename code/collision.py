"""One complete sweep: multiplicities N(pi) and 1 + chi^2.

Enumerates all n^n partner words of one sweep (n = 2..8), counts the multiplicity
N(pi) of each permutation, checks the Goldstein-Moews bound N(pi) <= 4^(n-q) Q_q
(q = number of cycles, Q_q = number of involutions of q points), checks N(id) = Q_n,
and prints 1 + chi^2(mu_n, U) = n! sum_pi (N(pi)/n^n)^2.
Usage: python3 collision.py   (needs numpy; n = 8 takes about a minute)
"""
import math
import numpy as np


def involutions(q):
    Q = [1, 1]
    for j in range(2, q + 1):
        Q.append(Q[-1] + (j - 1) * Q[-2])
    return Q[q]


print('n  n!  N(id)  Q_n  max N/(4^(n-q)Q_q)  1+chi^2')
for n in range(2, 9):
    W = n ** n
    words = np.arange(W, dtype=np.int64)
    perm = np.tile(np.arange(n, dtype=np.int8), (W, 1))  # perm[:, p] = card at position p
    rows = np.arange(W)
    for s in range(n):
        r = (words // n ** s) % n
        a = perm[:, s].copy()
        perm[:, s] = perm[rows, r]
        perm[rows, r] = a
    code = np.zeros(W, dtype=np.int64)
    for p in range(n):
        code = code * n + perm[:, p]
    vals, counts = np.unique(code, return_counts=True)
    assert len(vals) == math.factorial(n)
    worst = 0.0
    for v, c in zip(vals, counts):
        digs = [(int(v) // n ** (n - 1 - p)) % n for p in range(n)]
        seen, q = [False] * n, 0
        for i in range(n):
            if not seen[i]:
                q += 1
                j = i
                while not seen[j]:
                    seen[j] = True
                    j = digs[j]
        worst = max(worst, c / (4 ** (n - q) * involutions(q)))
    idcode = sum(p * n ** (n - 1 - p) for p in range(n))
    Nid = int(counts[np.searchsorted(vals, idcode)])
    chi = math.factorial(n) * sum(int(c) ** 2 for c in counts) / W ** 2
    print(n, math.factorial(n), Nid, involutions(n), '%.4f' % worst, '%.10f' % chi)
