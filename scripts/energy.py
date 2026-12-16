"""Energy of a trained state, optionally projected (zero momentum x C4v irrep x spin flip +).

    python scripts/energy.py runs/sq36 --samples 4096 [--project B1] [--params P]
"""
import argparse, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import train  # noqa: E402
import flax, netket as nk, numpy as np  # noqa: E402
from qmblhub.io import load_base_params  # noqa: E402
from qrec_verify import instance as I  # noqa: E402
from qmblhub.symmetry import Projected, characters, square_space_group  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--params", default=None); ap.add_argument("--samples", type=int, default=4096)
ap.add_argument("--project", default=None); ap.add_argument("--chunk", type=int, default=None)
ap.add_argument("--seed", type=int, default=21)
ap.add_argument("--chains", type=int, default=None, help="default 512, or 32 when projected")
a = ap.parse_args()
run = pathlib.Path(a.run); cfg = json.loads((run / "config.json").read_text())
inst = json.loads(pathlib.Path(cfg["instance_file"]).read_text())
system, hi, H, g, model, _, _ = train.setup(inst, cfg["hidden"], cfg["layers"], not cfg["no_jastrow"], 0,
                                            cfg.get("dtype", "f32"), cfg.get("activation", "tanh"),
                                            cfg.get("layernorm", False))
lx, ly = I.lattice_dims(inst); hp = I.hubbard_params(inst); n = lx * ly
raw = {"params": load_base_params(a.params or run / "state.msgpack")}
variables = {"params": raw["params"]}
chunk = a.chunk or 256
a.project = a.project or cfg.get("project")          # a projected run is evaluated projected
if a.project:
    if I.boundary_axes(inst) != ("P", "P") or lx != ly:
        raise SystemExit("--project needs a periodic square lattice (translations x C4v)")
    model = Projected(base=model, perms=tuple(map(tuple, square_space_group(lx, ly))), n_up=hp["n_up"],
                      n_dn=hp["n_dn"], chars=tuple(characters(lx, ly, True, a.project).tolist()))
    variables = {"params": {"base": raw["params"]}}
    chunk = a.chunk or 4
sa = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=min(a.chains or (32 if a.project else 512), a.samples), spin_symmetric=True)
vs = nk.vqs.MCState(sa, model, n_samples=a.samples, n_discard_per_chain=64, chunk_size=chunk, seed=a.seed)
vs.variables = variables
t0 = time.time()
E = vs.expect(H)
print(json.dumps({"E_site": float(E.mean.real) / n, "err_site": float(E.error_of_mean) / n,
                  "var_site": float(E.variance) / n, "R_hat": float(E.R_hat) if np.isfinite(E.R_hat) else None, "samples": a.samples,
                  "project": a.project, "seconds": time.time() - t0}))
