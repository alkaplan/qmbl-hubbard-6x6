"""Configurations and our own log psi (float64, qmblhub code) for `op_verify.py logpsi-check`.

    python scripts/logpsi_configs.py runs/sq36 --n 16 --out configs.npz
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import jax
jax.config.update("jax_enable_x64", True)
import train  # noqa: E402
import numpy as np, netket as nk  # noqa: E402
from qmblhub.io import load_base_params  # noqa: E402
from qrec_verify import instance as I  # noqa: E402
from qmblhub.symmetry import Projected, characters, square_space_group  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--n", type=int, default=16); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
run = pathlib.Path(a.run); cfg = json.loads((run / "config.json").read_text())
inst = json.loads(pathlib.Path(cfg["instance_file"]).read_text())
_, hi, _, _, model, _, _ = train.setup(inst, cfg["hidden"], cfg["layers"], not cfg["no_jastrow"], 0, "f64",
                                       cfg.get("activation", "tanh"), cfg.get("layernorm", False))
params = load_base_params(run / "state.msgpack")
if cfg.get("project"):
    lx, ly = I.lattice_dims(inst); hp = I.hubbard_params(inst)
    model = Projected(base=model, perms=tuple(map(tuple, square_space_group(lx, ly))), n_up=hp["n_up"],
                      n_dn=hp["n_dn"], chars=tuple(characters(lx, ly, True, cfg["project"]).tolist()))
    params = {"base": params}
x = np.asarray(hi.random_state(jax.random.PRNGKey(a.seed), a.n), dtype=np.int8)
params = jax.tree.map(lambda v: np.asarray(v, np.float64), params)
lp = np.asarray(model.apply({"params": params}, x.astype(np.float64)))
np.savez(a.out, x=x, logpsi=lp)
print(a.out, lp[:4])
