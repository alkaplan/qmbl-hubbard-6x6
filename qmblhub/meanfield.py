"""Unrestricted Hartree-Fock orbitals for the M0 initialisation of NNBF."""

import numpy as np


def hopping_matrix(n_sites, bonds, t1=1.0):
    T = np.zeros((n_sites, n_sites))
    for i, j, s in bonds:
        T[i, j] += -t1 * s
        T[j, i] += -t1 * s
    return T


def uhf(T, U, n_up, n_dn, iters=500, mix=0.5, seed=0, pin=0.1):
    rng = np.random.default_rng(seed)
    n = T.shape[0]
    nu = n_up / n + pin * rng.standard_normal(n)
    nd = n_dn / n - (nu - n_up / n)
    for _ in range(iters):
        eu, vu = np.linalg.eigh(T + U * np.diag(nd))
        ed, vd = np.linalg.eigh(T + U * np.diag(nu))
        Cu, Cd = vu[:, :n_up], vd[:, :n_dn]
        nu_new, nd_new = (Cu ** 2).sum(1), (Cd ** 2).sum(1)
        if max(abs(nu_new - nu).max(), abs(nd_new - nd).max()) < 1e-10:
            break
        nu, nd = mix * nu_new + (1 - mix) * nu, mix * nd_new + (1 - mix) * nd
    e = eu[:n_up].sum() + ed[:n_dn].sum() - U * (nu * nd).sum()
    return Cu, Cd, e


def generalized_orbitals(Cu, Cd, orb):
    """(2N, N_up + N_dn) matrix in NetKet's orbital order; orb[(site, sz)] -> orbital index."""
    n = Cu.shape[0]
    M = np.zeros((2 * n, Cu.shape[1] + Cd.shape[1]))
    for i in range(n):
        M[orb[(i, 0.5)], :Cu.shape[1]] = Cu[i]
        M[orb[(i, -0.5)], Cu.shape[1]:] = Cd[i]
    return M
