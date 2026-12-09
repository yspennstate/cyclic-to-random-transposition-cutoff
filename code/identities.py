"""Exact checks of the algebraic identities of Sections 4-5 on small decks.

For ordered m-tuples of distinct positions in Z_n:
 (a) dim of the harmonic space H_m (kernel of all coordinate-deletion maps) versus
     sum over nu |- m of f^nu * dim(n-m, nu)  (the top part, Lemma 4.1);
 (b) the harmonic star rule (Lemma 4.2): P_l f = G_l f and -P^-_l f = G^-_l f on H_m;
 (c) the expansion identity (Lemma 5.1) on (C^n)^{(x)m}, unsigned and twisted,
     and its invariance under slot permutations;
 (d) the block identity: Q_1...Q_H F = beta^{-H} P_1...P_H f on distinct rows, H = 2n;
 (e) the adjoint of a block is a reflected forward block (Lemma 5.5(ii));
 (f) ||K|_{H_m}||_op / rho_n^{mH} for H = 4n (compare Proposition 5.6; these small
     decks are far outside its range, and (n, m) = (8, 3), (9, 3) violate m <= n/4);
 (g) ||G_sweep||_HS^2 for the product over one sweep of the entrywise absolute
     values |G^(e)_l| of the star-rule kernels (compare Proposition 6.4).
Usage: python3 identities.py   (writes ../data/identities_output.txt relative to this file;
needs numpy; run with python 3.13.5 and numpy 2.5.5; a few seconds on two threads)
"""
import itertools, math, os
import numpy as np


def tuples(n, m):
    T = list(itertools.permutations(range(n), m))
    return T, {x: k for k, x in enumerate(T)}


def star(n, m, l, sign):
    T, idx = tuples(n, m)
    P = np.zeros((len(T), len(T)))
    for k, x in enumerate(T):
        for r in range(n):
            tau = {l: r, r: l}
            y = tuple(tau.get(p, p) for p in x)
            s = 1.0 if (r == l or sign == 0) else -1.0
            P[k, idx[y]] += s / n
    return P


def harmonic_basis(n, m):
    T, idx = tuples(n, m)
    rows = []
    for i in range(m):
        S, sidx = tuples(n, m - 1)
        D = np.zeros((len(S), len(T)))
        for k, x in enumerate(T):
            D[sidx[x[:i] + x[i + 1:]], k] = 1
        rows.append(D)
    D = np.vstack(rows)
    u, s, vt = np.linalg.svd(D)
    rank = (s > 1e-9).sum()
    return vt[rank:].T


def partitions(m, mx=None):
    if mx is None:
        mx = m
    if m == 0:
        yield ()
        return
    for k in range(min(m, mx), 0, -1):
        for rest in partitions(m - k, k):
            yield (k,) + rest


def dim(lam):
    n = sum(lam)
    conj = [sum(1 for p in lam if p > j) for j in range(lam[0])] if lam else []
    h = 1
    for i, p in enumerate(lam):
        for j in range(p):
            h *= (p - j - 1) + (conj[j] - i - 1) + 1
    return math.factorial(n) // h


def G_kernel(n, m, l, sign, plus=False):
    T, idx = tuples(n, m)
    G = np.zeros((len(T), len(T)))
    for k, x in enumerate(T):
        if l not in x:
            G[k, k] += (n - m - (2 if sign else 0)) / n
            for i in range(m):
                G[k, idx[x[:i] + (l,) + x[i + 1:]]] += 1 / n
        else:
            i = x.index(l)
            for j in range(m):
                if j != i:
                    y = list(x); y[i], y[j] = y[j], y[i]
                    G[k, idx[tuple(y)]] += 1 / n
            if sign:
                G[k, k] += (2 if plus else -2) / n
    return G


def kron_list(mats):
    out = np.array([[1.0]])
    for A in mats:
        out = np.kron(out, A)
    return out


def slot_perm(n, m, sigma):
    N = n ** m
    S = np.zeros((N, N))
    for k, x in enumerate(itertools.product(range(n), repeat=m)):
        y = tuple(x[sigma[c]] for c in range(m))
        S[k, np.ravel_multi_index(y, (n,) * m)] = 1
    return S


def Q_ops(n, m, l, sign):
    beta = 1 - (m + (2 if sign else 0)) / n
    r = 1 / (n * beta)
    I = np.eye(n)
    T = np.diag([0.0 if x == l else 1.0 for x in range(n)])
    U = np.zeros((n, n)); U[[x for x in range(n) if x != l], l] = 1
    D = np.zeros((n, n)); D[l, l] = 1
    R = T + r * U
    Pi = []
    for i in range(m):
        S = sum(slot_perm(n, m, [j if c == i else (i if c == j else c) for c in range(m)]) for j in range(m) if j != i)
        if sign:
            S = S - 2 * np.eye(n ** m)
        Pi.append(S)
    one = lambda i, A, B: kron_list([A if c == i else B for c in range(m)])
    Qu = kron_list([T] * m) + r * sum(one(i, U, T) for i in range(m)) + r * sum(one(i, D, T) @ Pi[i] for i in range(m))
    Qe = kron_list([R] * m)
    for d in range(2, m + 1):
        for S in itertools.combinations(range(m), d):
            Qe += (-1) ** (d - 1) * (d - 1) * r ** d * kron_list([U if c in S else R for c in range(m)])
    for i in range(m):
        others = [c for c in range(m) if c != i]
        for d in range(0, m):
            for S in itertools.combinations(others, d):
                Qe += r * (-r) ** d * kron_list([D if c == i else (U if c in S else R) for c in range(m)]) @ Pi[i]
    return Qu, Qe, beta


out = []
pr = lambda *a: (print(*a), out.append(' '.join(str(b) for b in a)))

pr('(a) n m dim H_m  sum_nu f^nu dim(n-m,nu)')
for n, m in ((6, 2), (7, 2), (7, 3), (8, 3), (8, 4)):
    B = harmonic_basis(n, m)
    top = sum(dim(nu) * dim((n - m,) + nu) for nu in partitions(m))
    pr(n, m, B.shape[1], top)

pr('(b) n m sign max|P f - G f| over H_m and all active sites')
for n, m in ((7, 2), (8, 3), (8, 4)):
    B = harmonic_basis(n, m)
    for sign in (0, 1):
        e = 0
        for l in range(n):
            P = star(n, m, l, sign)
            G = G_kernel(n, m, l, sign)
            e = max(e, np.abs((P if sign == 0 else -P) @ B - G @ B).max())
        pr(n, m, sign, '%.1e' % e)

pr('(c) n m sign max|Q_unexpanded - Q_expanded|  max|S Q - Q S|')
for n, m in ((6, 2), (6, 3), (7, 3)):
    for sign in (0, 1):
        e1 = e2 = 0
        for l in range(n):
            Qu, Qe, _ = Q_ops(n, m, l, sign)
            e1 = max(e1, np.abs(Qu - Qe).max())
            for sigma in itertools.permutations(range(m)):
                S = slot_perm(n, m, list(sigma))
                e2 = max(e2, np.abs(S @ Qe - Qe @ S).max())
        pr(n, m, sign, '%.1e' % e1, '%.1e' % e2)

pr('(d) n m sign H max relative error of beta^H Q_1..Q_H F against P_1..P_H f on distinct rows')
for n, m in ((6, 2), (7, 3)):
    T, idx = tuples(n, m)
    B = harmonic_basis(n, m)
    rows = [np.ravel_multi_index(x, (n,) * m) for x in T]
    for sign in (0, 1):
        H = 2 * n
        Qs = [Q_ops(n, m, s % n, sign) for s in range(n)]
        beta = Qs[0][2]
        F = np.zeros((n ** m, B.shape[1])); F[rows] = B
        X = F.copy(); Y = B.copy()
        for s in reversed(range(H)):
            X = Qs[s % n][1] @ X
            P = star(n, m, s % n, sign)
            Y = (P if sign == 0 else -P) @ Y
        err = np.abs(beta ** H * X[rows] - Y).max() / np.abs(Y).max()
        pr(n, m, sign, H, '%.1e' % err)

pr('(e) n m sign max|K^* - Psi^{-1} K_reflected Psi|  (H = n+3 steps from phase 2)')
for n, m in ((7, 2), (7, 3)):
    T, idx = tuples(n, m)
    Psi = np.zeros((len(T), len(T)))
    for k, x in enumerate(T):
        Psi[k, idx[tuple((-p) % n for p in x)]] = 1
    for sign in (0, 1):
        s0, H = 2, n + 3
        Ps = [star(n, m, l, sign) for l in range(n)]
        K = np.eye(len(T))
        for s in range(s0, s0 + H):
            K = K @ Ps[s % n]
        sp = -(s0 + H - 1)
        K2 = np.eye(len(T))
        for s in range(sp, sp + H):
            K2 = K2 @ Ps[s % n]
        pr(n, m, sign, '%.1e' % np.abs(K.T - Psi.T @ K2 @ Psi).max())

pr('(f) n m sign ||K|_{H_m}||_op / rho^{mH}, H = 4n')
for n, m in ((8, 2), (9, 2), (10, 2), (8, 3), (9, 3)):
    q = 1 - 1 / n
    M = np.zeros((n, n)); M[0, :] = 1 / n
    for i in range(1, n):
        M[i, 1] += 1 / n; M[i, (i + 1) % n] += q
    rho = np.sort(np.abs(np.linalg.eigvals(M)))[-2]
    B = harmonic_basis(n, m)
    for sign in (0, 1):
        Ps = [star(n, m, l, sign) for l in range(n)]
        K = np.eye(len(Ps[0]))
        for s in range(4 * n):
            K = K @ Ps[s % n]
        nr = np.linalg.norm(B.T @ K @ B, 2)
        pr(n, m, sign, '%.3f' % (nr / rho ** (m * 4 * n)))

pr('(g) n m sign ||G_sweep||_HS^2 (positive kernel, self term +2/n when signed)')
for n in (8, 10):
    for m in (1, 2, 3):
        for sign in (0, 1):
            G = np.eye(len(tuples(n, m)[0]))
            for l in range(n):
                G = G @ G_kernel(n, m, l, sign, plus=True)
            pr(n, m, sign, '%.4f' % (G ** 2).sum())

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'identities_output.txt')
open(path, 'w').write('\n'.join(out) + '\n')
