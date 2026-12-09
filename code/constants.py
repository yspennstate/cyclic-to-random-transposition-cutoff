"""Constants of the cyclic-to-random shuffle.

Computes the first upper-half-plane root zeta of exp(z) = 1 + z, a = 1 + Re zeta,
the cutoff constant 1/(2a), the constant 1/|1+zeta| of the arXiv version of
Mossel-Peres-Sinclair, the sign of g(y) = y cot y - 1 - log(y/sin y) at the
bracketing points used in Lemma 3.2, the next root and 1/(2(1+Re z_2)), the closed form
-1-W_{-2}(-1/e) of zeta (Lambert W, mpmath branch numbering), and the integral of |phi|^2.
Usage: python3 constants.py > ../data/constants.txt   (needs mpmath; run with mpmath 1.4.1)
"""
import mpmath as mp

mp.mp.dps = 40


def root(j):
    # root with imaginary part in (2 pi j, 2 pi j + pi/2)
    g = lambda y: y * mp.cot(y) - 1 - mp.log(y / mp.sin(y))
    y = mp.findroot(g, (2 * mp.pi * j + mp.pi / 4 + mp.mpf('1e-6'), 2 * mp.pi * j + mp.pi / 2 - mp.mpf('1e-6')), solver='bisect')
    x = mp.log(y / mp.sin(y))
    z = mp.mpc(x, y)
    z = mp.findroot(lambda w: mp.exp(w) - 1 - w, z)
    return z


z1 = root(1)
z2 = root(2)
x, y = z1.real, z1.imag
a = 1 + x
g = lambda y: y * mp.cot(y) - 1 - mp.log(y / mp.sin(y))
print('zeta_1          =', mp.nstr(z1, 15))
print('|exp(z)-1-z|    =', mp.nstr(abs(mp.exp(z1) - 1 - z1), 3))
print('a = 1+Re zeta   =', mp.nstr(a, 15))
print('1/(2a)          =', mp.nstr(1 / (2 * a), 15))
print('1/|1+zeta|      =', mp.nstr(1 / abs(1 + z1), 15))
print('|1+zeta|=e^x    =', mp.nstr(abs(1 + z1), 15), ' 4*pi =', mp.nstr(4 * mp.pi, 10))
print('g(2pi+pi/4)     =', mp.nstr(g(2 * mp.pi + mp.pi / 4), 10))
print('g(2pi+pi/2)     =', mp.nstr(g(2 * mp.pi + mp.pi / 2), 10))
print('zeta_2          =', mp.nstr(z2, 12), ' |1+zeta_2| =', mp.nstr(abs(1 + z2), 10))
print('1/(2(1+Re z_2)) =', mp.nstr(1 / (2 * (1 + z2.real)), 9))
w = -1 - mp.lambertw(-1 / mp.e, -2)
print('-1-W_{-2}(-1/e) =', mp.nstr(w, 15), ' |difference from zeta_1| =', mp.nstr(abs(w - z1), 3))
phi = lambda u: ((1 + z1) * mp.exp(-z1 * u) - 1) / z1
I1 = mp.quad(lambda u: abs(phi(u)) ** 2, [0, 1])
print('int |phi|^2     =', mp.nstr(I1, 15), ' 1/(2x) =', mp.nstr(1 / (2 * x), 15))
print('int e^{2 pi i u} phi(u) du =', mp.nstr(mp.quad(lambda u: mp.exp(2j * mp.pi * u) * phi(u), [0, 1]), 12),
      ' 1/(zeta-2 pi i) =', mp.nstr(1 / (z1 - 2j * mp.pi), 12))
