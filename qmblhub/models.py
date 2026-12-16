"""Neural-network backflow (NNBF) Slater wave function for the Hubbard model.

log psi(x) = log det M(x)[occ(x)] + Jastrow(x),  M(x) = M0 + MLP(x)

x is a configuration in NetKet's SpinOrbitalFermions order (0/1 per spin orbital, 2N entries).
M has one row per spin orbital and one column per electron (generalized orbitals), so the
same module works for any (N_up, N_dn) sector.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp


class NNBF(nn.Module):
    n_orbitals: int          # 2 * number of sites
    n_electrons: int
    hidden: int = 128
    n_layers: int = 1
    jastrow: bool = True
    activation: str = "tanh"     # tanh | relu | gelu
    layernorm: bool = False
    param_dtype: type = jnp.float64

    @nn.compact
    def __call__(self, x):
        x = jnp.asarray(x)
        batch_shape = x.shape[:-1]
        x = x.reshape(-1, self.n_orbitals).astype(self.param_dtype)

        M0 = self.param("M0", nn.initializers.normal(0.1), (self.n_orbitals, self.n_electrons), self.param_dtype)

        h = 2.0 * x - 1.0
        for i in range(self.n_layers):
            h = nn.Dense(self.hidden, param_dtype=self.param_dtype, name=f"dense_{i}")(h)
            if self.layernorm:
                h = nn.LayerNorm(param_dtype=self.param_dtype, name=f"ln_{i}")(h)
            h = {"tanh": jnp.tanh, "relu": nn.relu, "gelu": nn.gelu}[self.activation](h)
        dM = nn.Dense(self.n_orbitals * self.n_electrons, param_dtype=self.param_dtype,
                      kernel_init=nn.initializers.zeros, name="backflow")(h)
        M = M0[None] + dM.reshape(-1, self.n_orbitals, self.n_electrons)

        occ = jax.vmap(lambda xi: jnp.nonzero(xi > 0.5, size=self.n_electrons)[0])(x)
        A = jnp.take_along_axis(M, occ[:, :, None], axis=1)
        sign, logabs = jnp.linalg.slogdet(A)
        out = logabs.astype(jnp.complex128) + jnp.where(sign < 0, 1j * jnp.pi, 0.0)

        if self.jastrow:
            n_sites = self.n_orbitals // 2
            n = x[:, :n_sites] + x[:, n_sites:]
            V = self.param("V", nn.initializers.zeros, (n_sites, n_sites), self.param_dtype)
            V = 0.5 * (V + V.T)
            out = out + 0.5 * jnp.einsum("bi,ij,bj->b", n, V, n)
        return out.reshape(batch_shape)
