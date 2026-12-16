"""Space-group (+ spin-flip) projection of a fermionic lattice wave function.

psi_G(x) = sum_g chi(g) sign(g, x) psi(g x)

g permutes lattice sites (translations x point group of the square lattice) and optionally swaps
the spin species. sign(g, x) is the fermionic sign of reordering the creation operators after the
permutation, in NetKet's SpinOrbitalFermions order (all orbitals of one spin, then the other).
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


def square_space_group(lx, ly, point_group=True, translations=True):
    """Site permutations perm[g, i] = image of site i (sites i = x * ly + y), translations x C4v."""
    ops = []
    pg = [(1, 0, 0, 1)]
    if point_group:
        pg = [(1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0),
              (-1, 0, 0, 1), (1, 0, 0, -1), (0, 1, 1, 0), (0, -1, -1, 0)]
        if lx != ly:
            pg = [p for p in pg if p[1] == 0]
    for a, b, c, d in pg:
        for tx in range(lx if translations else 1):
            for ty in range(ly if translations else 1):
                perm = np.empty(lx * ly, dtype=np.int32)
                for x in range(lx):
                    for y in range(ly):
                        X = (a * x + b * y + tx) % lx
                        Y = (c * x + d * y + ty) % ly
                        perm[x * ly + y] = X * ly + Y
                ops.append(perm)
    return np.stack(ops)


# C4v characters in the order of square_space_group's point-group operations:
# E, C4, C2, C4^3, sigma_x, sigma_y, sigma_d, sigma_d'
C4V = {"A1": (1, 1, 1, 1, 1, 1, 1, 1), "A2": (1, 1, 1, 1, -1, -1, -1, -1),
       "B1": (1, -1, 1, -1, 1, 1, -1, -1), "B2": (1, -1, 1, -1, -1, -1, 1, 1)}


def characters(lx, ly, point_group=True, irrep="A1", translations=True):
    """chi(g) per permutation of square_space_group(lx, ly, point_group), zero momentum."""
    n_pg = 8 if (point_group and lx == ly) else (4 if point_group else 1)
    ch = C4V[irrep] if n_pg == 8 else (1, 1, 1, 1)[:n_pg]
    return np.repeat(np.asarray(ch[:n_pg], dtype=np.int32), lx * ly if translations else 1)


def _perm_parity(pos):
    """(-1)^(number of inversions) of a 1-D integer array."""
    inv = jnp.sum(jnp.triu(pos[:, None] > pos[None, :], k=1))
    return 1 - 2 * (inv % 2)


class Projected(nn.Module):
    """Wraps a module `base` (log psi of configurations of 2N spin orbitals)."""
    base: nn.Module
    perms: np.ndarray                 # (G, N) site permutations; tuple-converted for hashing
    n_up: int
    n_dn: int
    spin_flip: bool = True
    spin_flip_char: int = 1
    chars: tuple | None = None        # chi(g) per permutation (default all +1)
    map_batch: int = 4                # configurations whose images go through `base` together

    @nn.compact
    def __call__(self, x):
        perms = jnp.asarray(np.asarray(self.perms))
        G, n = perms.shape
        batch_shape = x.shape[:-1]
        x = x.reshape(-1, 2 * n)

        def images(xi):
            blocks = xi.reshape(2, n)                         # [spin block 0, spin block 1]
            def one(p):
                inv = jnp.argsort(p)                          # new[p[i]] = old[i]
                new = blocks[:, inv]
                s = 1
                for k, ne in ((0, self.n_dn), (1, self.n_up)):
                    occ = jnp.nonzero(blocks[k] > 0, size=ne)[0]
                    s = s * _perm_parity(p[occ])
                return new.reshape(-1), s
            xs, ss = jax.vmap(one)(perms)
            if self.chars is not None:
                ss = ss * jnp.asarray(np.asarray(self.chars))
            if self.spin_flip:
                flipped = xs.reshape(G, 2, n)[:, ::-1].reshape(G, 2 * n)
                s_flip = (1 - 2 * ((self.n_up * self.n_dn) % 2)) * self.spin_flip_char
                xs = jnp.concatenate([xs, flipped])
                ss = jnp.concatenate([ss, ss * s_flip])
            return xs, ss

        xs, ss = jax.vmap(images)(x)                          # (B, G', 2N), (B, G')
        B, Gp = ss.shape
        if self.is_initializing() or B <= self.map_batch:
            logs = self.base(xs.reshape(B * Gp, 2 * n)).reshape(B, Gp)
        else:                                                 # bounded memory: B * |G| images otherwise
            base, bvars = self.base.clone(parent=None), self.base.variables
            logs = jax.lax.map(lambda xb: base.apply(bvars, xb), xs, batch_size=self.map_batch)
        logs = logs + jnp.where(ss < 0, 1j * jnp.pi, 0.0)
        m = jnp.max(logs.real, axis=1, keepdims=True)
        out = jnp.log(jnp.sum(jnp.exp(logs - m), axis=1)) + m[:, 0]
        return out.reshape(batch_shape)


class Lanczos(nn.Module):
    """One Lanczos step on a base state: psi1 = (1 + alpha H) psi, so
    log psi1(x) = log psi(x) + log(1 + alpha E_loc(x)).  `terms` is a HubbardTerms."""
    base: nn.Module
    terms: object
    alpha_init: float = 0.0

    @nn.compact
    def __call__(self, x):
        alpha = self.param("alpha", lambda *_: jnp.asarray(self.alpha_init, jnp.float64))
        n2 = x.shape[-1]
        batch_shape = x.shape[:-1]
        x = x.reshape(-1, n2)
        diag, xs, mels = jax.vmap(self.terms.connected)(x)          # (B,), (B, K, 2N), (B, K)
        B, K = mels.shape
        lp = self.base(jnp.concatenate([x[:, None], xs], axis=1).reshape(B * (K + 1), n2)).reshape(B, K + 1)
        eloc = diag + jnp.sum(mels * jnp.exp(lp[:, 1:] - lp[:, :1]), axis=1)
        out = lp[:, 0] + jnp.log((1.0 + alpha * eloc).astype(jnp.complex128))
        return out.reshape(batch_shape)
