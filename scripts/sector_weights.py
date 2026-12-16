"""Weight of each symmetry sector in a state: w_G = <psi|P_G|psi>/<psi|psi> = E_{|psi|^2}[(P_G psi)(x)/psi(x)],
for zero momentum, each C4v irrep and both spin-flip parities. Cheap (no local energies); the ground
state's sector should carry the largest weight.

    python scripts/sector_weights.py runs/sq36 [--params P] [--samples 2048]
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import train  # noqa: E402
import flax, jax, jax.numpy as jnp, numpy as np, netket as nk  # noqa: E402
from qmblhub.io import load_base_params  # noqa: E402
from qrec_verify import instance as I  # noqa: E402
from qmblhub.symmetry import C4V, _perm_parity, square_space_group  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--params", default=None); ap.add_argument("--samples", type=int, default=2048)
a = ap.parse_args()
run = pathlib.Path(a.run); cfg = json.loads((run / "config.json").read_text())
inst = json.loads(pathlib.Path(cfg["instance_file"]).read_text())
system, hi, H, g, model, _, _ = train.setup(inst, cfg["hidden"], cfg["layers"], not cfg["no_jastrow"], 0,
                                            cfg.get("dtype", "f32"), cfg.get("activation", "tanh"),
                                            cfg.get("layernorm", False))
lx, ly = I.lattice_dims(inst); hp = I.hubbard_params(inst); n = lx * ly
if I.boundary_axes(inst) != ("P", "P") or lx != ly:
    raise SystemExit("sector weights need a periodic square lattice (translations x C4v)")
raw = {"params": load_base_params(a.params or run / "state.msgpack")}
variables = {"params": raw["params"]}
perms = jnp.asarray(square_space_group(lx, ly))
G = perms.shape[0]
sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=min(1024, a.samples), spin_symmetric=True)
vs = nk.vqs.MCState(sa, model, n_samples=a.samples, n_discard_per_chain=64, chunk_size=64, seed=11)
vs.variables = variables
xc = np.asarray(vs.sample())                                    # (chains, samples, 2N)
x = jnp.asarray(xc.reshape(-1, 2 * n))

@jax.jit
def ratios(xi):
    blocks = xi.reshape(2, n)
    def one(p):
        new = blocks[:, jnp.argsort(p)]
        s = 1
        for k, ne in ((0, hp["n_dn"]), (1, hp["n_up"])):
            s = s * _perm_parity(p[jnp.nonzero(blocks[k] > 0, size=ne)[0]])
        return new.reshape(-1), s
    xs, ss = jax.vmap(one)(perms)
    flipped = xs.reshape(G, 2, n)[:, ::-1].reshape(G, 2 * n)
    l0 = model.apply(variables, xi[None])[0]
    r = jnp.exp(model.apply(variables, jnp.concatenate([xs, flipped])) - l0).real
    sflip = 1 - 2 * ((hp["n_up"] * hp["n_dn"]) % 2)
    return jnp.stack([ss * r[:G], ss * sflip * r[G:]])          # (2, G): g x and flip(g x)

R = np.concatenate([np.asarray(jax.lax.map(ratios, x[i:i + 64])) for i in range(0, len(x), 64)])  # (B, 2, G)
npg = 8
res = {}
# P_irrep = (dim/|G|) sum_g chi(g) g; E is 2-dimensional
for irrep, ch in list(C4V.items()) + [("E", (2, 0, -2, 0, 0, 0, 0, 0))]:
    chi = np.repeat(np.asarray(ch), n)
    dim = ch[0]
    for fname, fc in (("flip+", 1), ("flip-", -1)):
        v = dim * (R[:, 0] @ chi + fc * (R[:, 1] @ chi)) / (2 * G)
        st = nk.stats.statistics(v.reshape(xc.shape[:-1]))
        res[f"{irrep} {fname}"] = (float(st.mean.real), float(st.error_of_mean))
for k, (m, e) in sorted(res.items(), key=lambda t: -t[1][0]):
    print(f"{k:10s} {m:.5f} +- {e:.5f}")
