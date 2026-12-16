"""Hubbard Hamiltonian action in pure JAX: connected configurations and matrix elements of
H = -sum_<ij>,s t_ij s_ij (c+_is c_js + h.c.) + U sum_i n_iup n_idn
in NetKet's SpinOrbitalFermions order, with the standard fermionic sign
(-1)^(occupied orbitals strictly between the two orbitals of a hop).
Used for the Lanczos-step state and for a bounded local-energy kernel."""

import jax.numpy as jnp
import numpy as np


class HubbardTerms:
    def __init__(self, n_sites, bonds, orb, U, t1=1.0, nnn_bonds=(), t2=0.0, n_electrons=None):
        """bonds: (i, j, s) from qrec_verify.hamiltonians.square_bonds; orb[(site, sz)] -> orbital."""
        a, b, w = [], [], []
        for bl, t in ((bonds, t1), (nnn_bonds, t2)):
            if t == 0:
                continue
            for i, j, s in bl:
                for sz in (-0.5, 0.5):
                    p, q = orb[(i, sz)], orb[(j, sz)]
                    a += [p, q]; b += [q, p]; w += [-t * s, -t * s]
        self.a = np.asarray(a, np.int32)          # c+_a c_b with weight w
        self.b = np.asarray(b, np.int32)
        self.w = np.asarray(w)
        self.up = np.asarray([orb[(i, 0.5)] for i in range(n_sites)], np.int32)
        self.dn = np.asarray([orb[(i, -0.5)] for i in range(n_sites)], np.int32)
        self.U = float(U)
        self.n_conn = len(a)
        if n_electrons is not None:     # at most one hop per (electron, neighbour)
            z = 4 * ((t1 != 0) + (t2 != 0 and len(nnn_bonds) > 0))
            self.n_conn = min(self.n_conn, int(n_electrons) * z)

    def connected(self, x):
        """x (2N,) -> diag (scalar), xs (K, 2N), mels (K,) (zero where the hop is blocked)."""
        x = x.astype(jnp.int32)
        diag = self.U * jnp.sum(x[self.up] * x[self.dn])
        a, b = jnp.asarray(self.a), jnp.asarray(self.b)
        ok = (x[b] == 1) & (x[a] == 0)
        lo, hi = jnp.minimum(a, b), jnp.maximum(a, b)
        cs = jnp.concatenate([jnp.zeros(1, jnp.int32), jnp.cumsum(x)])
        between = cs[hi] - cs[lo + 1]                 # occupied orbitals strictly between lo and hi
        sign = 1 - 2 * (between % 2)
        eye = jnp.eye(x.shape[0], dtype=jnp.int32)
        mels = jnp.where(ok, jnp.asarray(self.w) * sign, 0.0)
        if self.n_conn < len(self.a):
            idx = jnp.nonzero(ok, size=self.n_conn, fill_value=0)[0]
            ok, a, b, mels = ok[idx] & (jnp.arange(self.n_conn) < ok.sum()), a[idx], b[idx], mels[idx]
            mels = jnp.where(ok, mels, 0.0)
        xs = x[None] - eye[b] + eye[a]
        xs = jnp.where(ok[:, None], xs, x[None])
        return diag, xs.astype(jnp.int8), mels
