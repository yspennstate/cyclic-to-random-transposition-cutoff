"""One-card chain of the cyclic-to-random shuffle in the rotating frame.

(i)  checks the spectral expansion (eq. (5) of the paper, Lemma 3.1) against
     floating-point matrix powers for n = 5, 8, 13, 31 and t in {1, 2, n, 4n};
(ii) prints rho_n (largest nontrivial eigenvalue modulus), -n log rho_n, and the
     ratio max_{i,j} |n M^t(i,j) - 1| / rho_n^t maximised over 4n <= t <= 12n
     (n = 16, 64, 256) and at t = 4n (n = 1024).
In (ii) the ratio is evaluated through the spectral sum
     (n M^t(i,j) - 1) / rho_n^t = sum_gamma (q gamma / rho_n)^t f(i) w(j) / (A - 1),
with the roots gamma of p_n polished by Newton's method in 60-digit arithmetic.
Every factor (q gamma / rho_n)^t has modulus at most 1, so the result is not
affected by rounding.  (Floating-point matrix powers are not usable for this
ratio once rho_n^t is below about 1e-15: for t near 12n the absolute rounding
error of n M^t - 1 then dominates the quotient.)
Usage: python3 onecard.py > ../data/onecard.txt
Needs numpy and mpmath (run with python 3.13.5, numpy 2.5.5, mpmath 1.4.1);
about ten seconds on two threads.
"""
import numpy as np
import mpmath as mp

mp.mp.dps = 60


def M_of(n):
    M = np.zeros((n, n))
    M[0, :] = 1.0 / n
    for i in range(1, n):
        M[i, 1] += 1.0 / n
        M[i, (i + 1) % n] += 1.0 - 1.0 / n
    return M


def roots(n):
    """The n-2 roots gamma != 1 of p_n(g) = (n-1) g^n - n g^(n-1) + 1, to about 50 digits."""
    N = n - 1
    q = 1 - 1 / n
    lam = np.linalg.eigvals(M_of(n))
    lam = lam[(abs(lam - 1) > 1e-8) & (abs(lam) > 1e-8)]  # lambda = q gamma
    out = []
    for g0 in lam / q:
        g = mp.mpc(g0)
        for _ in range(100):
            d = (N * g ** n - n * g ** (n - 1) + 1) / (n * N * g ** (n - 2) * (g - 1))
            g -= d
            if abs(d) < mp.mpf(10) ** (-50):
                break
        out.append(g)
    assert len(out) == n - 2
    assert min(abs(out[i] - out[j]) for i in range(n - 2) for j in range(i)) > 1e-6  # distinct
    assert max(abs(N * g ** n - n * g ** (n - 1) + 1) for g in out) < mp.mpf(10) ** (-40)
    return out


def spectral_terms(n):
    """Return rho_n and the arrays F, W (n x (n-2)), base = q gamma / rho_n, den = A - 1.

    Rows of F and W are indexed by the states 0, 1, ..., n-1."""
    gs = roots(n)
    N = n - 1
    q = 1 - mp.mpf(1) / n
    rho = max(abs(q * g) for g in gs)
    base = np.array([complex(q * g / rho) for g in gs])
    g = np.array([complex(x) for x in gs])
    A = np.array([complex(n - N * x) for x in gs])
    j = np.arange(1, n + 1)[:, None]  # index n stands for state 0
    F = A[None, :] * g[None, :] ** (j - 1) - 1
    W = g[None, :] ** (1 - j) - 1
    perm = np.r_[n - 1, np.arange(n - 1)]
    return float(rho), F[perm], W[perm], base, A - 1


def spectral(n, t):
    """n M^t - 1 from the spectral sum (5), as a real n x n array."""
    rho, F, W, base, den = spectral_terms(n)
    return ((F * ((rho * base) ** t / den)) @ W.T).real


print('spectral expansion check: n t max|nM^t-1 - expansion|')
for n in (5, 8, 13, 31):
    M = M_of(n)
    for t in (1, 2, n, 4 * n):
        Mt = np.linalg.matrix_power(M, t)
        print(n, t, '%.2e' % np.abs(n * Mt - 1 - spectral(n, t)).max())

print('n  rho_n  -n*log(rho_n)  max_t max|nM^t-1|/rho^t  (t range)  argmax t/n')
for n, tmax in ((16, 12), (64, 12), (256, 12), (1024, 4)):
    rho, F, W, base, den = spectral_terms(n)
    best, arg = -1.0, None
    for t in range(4 * n, tmax * n + 1):
        val = np.abs(((F * (base ** t / den)) @ W.T).real).max()
        if val > best:
            best, arg = val, t
    print(n, '%.6f' % rho, '%.4f' % (-n * np.log(rho)), '%.2f' % best,
          '[%d n, %d n]' % (4, tmax), '%.3f' % (arg / n))
