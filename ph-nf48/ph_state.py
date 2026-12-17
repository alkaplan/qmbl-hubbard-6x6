"""Particle-hole mirror of the verified 6x6 U=4 12+12 state for Hubbard/square_36_P_24_4.

psi'(y) = s(1-y) psi(1-y), s(x) = prod_{occ a} eta_i (-1)^a = (-1)^{sum_occ x_coord}  (site i = x*L + y, L even).
Under c_i -> eta_i c_i^dag: H_{24+24} -> H_{12+12} + U (L - N) = H_{12+12} + 48.
"""
import importlib.util, os, copy
import flax.linen as nn
import jax.numpy as jnp
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("base_state", os.path.join(_here, "base_state.py"))
_base = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_base)


class PHMirror(nn.Module):
    base: nn.Module
    xsign: tuple       # per spin-orbital: x coordinate parity of its site
    sign_on: bool = True

    @nn.compact
    def __call__(self, y):
        x = 1 - jnp.asarray(y)
        out = self.base(x)
        if self.sign_on:
            par = jnp.sum(x * jnp.asarray(self.xsign, x.dtype), axis=-1) % 2
            out = out + jnp.where(par > 0.5, 1j * jnp.pi, 0.0)
        return out


def build_model(instance, sign_on=True):
    n = int(instance["n_sites"]); nf = int(instance["params"]["Nf"]); L = int(round(n ** 0.5))
    hole = copy.deepcopy(instance); hole["params"] = dict(instance["params"], Nf=n - nf)
    xs = tuple(((i // L) % 2) for i in range(n)) * 2
    return PHMirror(base=_base.build_model(hole), xsign=xs, sign_on=sign_on)
