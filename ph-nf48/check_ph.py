"""Check the particle-hole mirror against the verifier's Hamiltonian: E_loc'(1-x) - E_loc(x) must be U*(L - N) = 48
on every configuration x of the 12+12 sector (and is not without the sign, which shows the test bites).
Also writes state_ph.msgpack, the base parameters nested under the mirror's `base` submodule (the --params file).

    python ph-nf48/check_ph.py --verifier ../verifier      # reads ../state/state.msgpack
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--verifier", default=os.path.join(ROOT, "..", "verifier"))
ap.add_argument("--configs", type=int, default=4)
a = ap.parse_args()
sys.path.insert(0, a.verifier); sys.path.insert(0, HERE)
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from flax import serialization
from qrec_verify import hamiltonians as Hm
import ph_state

inst_m = json.load(open(os.path.join(HERE, "square_36_P_24_4.json")))
inst_o = json.load(open(os.path.join(ROOT, "instances/Hubbard/square_36_P_12_4.json")))
H_m = Hm.hubbard(6, 6, 24, 24, 4.0, jax_operator=False)[1]
H_o = Hm.hubbard(6, 6, 12, 12, 4.0, jax_operator=False)[1]
base = ph_state._base.build_model(inst_o)
x0 = jnp.zeros((1, 72)).at[0, :12].set(1).at[0, 36:48].set(1)
var = serialization.from_bytes(base.init(jax.random.PRNGKey(0), x0), open(os.path.join(ROOT, "state", "state.msgpack"), "rb").read())
rng = np.random.default_rng(0)


def rand_cfg(nf):
    x = np.zeros(72)
    x[rng.choice(36, nf, replace=False)] = 1
    x[36 + rng.choice(36, nf, replace=False)] = 1
    return x


def eloc(H, f, x):
    xp, mels = H.get_conn(np.asarray(x))
    return complex(np.sum(mels * np.exp(np.asarray(f(jnp.asarray(xp))) - complex(f(jnp.asarray(x)[None])[0]))))


f_o = jax.jit(lambda x: base.apply(var, x))
vm = {k: {"base": v} for k, v in var.items()}
open(os.path.join(HERE, "state_ph.msgpack"), "wb").write(serialization.to_bytes(vm))   # the mirror's own variables
for sign_on in (True, False):
    mir = ph_state.build_model(inst_m, sign_on=sign_on)
    f_m = jax.jit(lambda y, mir=mir: mir.apply(vm, y))
    d = [eloc(H_m, f_m, 1 - x) - eloc(H_o, f_o, x) for x in (rand_cfg(12) for _ in range(a.configs))]
    print("sign" if sign_on else "no sign", np.round(np.real(d), 9), "max |imag|", np.max(np.abs(np.imag(d))))
