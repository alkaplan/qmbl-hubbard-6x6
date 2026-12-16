"""Train an NNBF state for a QMBL Hubbard instance with VMC + SR (MinSR / NTK form) on GPU.

    python train.py --instance-file instances/Hubbard/square_36_P_12_4.json --out runs/sq36 \
        --hidden 128 --samples 4096 --iters 2000
"""

import argparse
import json
import os
import pathlib
import sys
import time

import numpy as np

VERIFIER = os.environ.get("QMBL_VERIFIER", str(pathlib.Path(__file__).resolve().parent.parent / "verifier"))
sys.path.insert(0, VERIFIER)

import flax  # noqa: E402
import jax  # noqa: E402
import netket as nk  # noqa: E402
import optax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from qrec_verify import hamiltonians as HAM  # noqa: E402
from qrec_verify import instance as I  # noqa: E402

from qmblhub.meanfield import generalized_orbitals, hopping_matrix, uhf  # noqa: E402
from qmblhub.models import NNBF  # noqa: E402
from qmblhub.symmetry import Projected, characters, square_space_group  # noqa: E402


def setup(inst, hidden, n_layers, jastrow, seed, dtype="f32", activation="tanh", layernorm=False):
    system = HAM.build(inst)
    hi, H, g = system.hilbert, system.hamiltonian, system.graph
    hp = I.hubbard_params(inst)
    lx, ly = I.lattice_dims(inst)
    nn_bonds, nnn_bonds = HAM.square_bonds(lx, ly, I.boundary_axes(inst))
    n = lx * ly
    T = hopping_matrix(n, nn_bonds, hp["t1"]) + hopping_matrix(n, nnn_bonds, hp["t2"])
    best = None
    for s in range(8):
        Cu, Cd, e = uhf(T, hp["U"], hp["n_up"], hp["n_dn"], seed=seed + s)
        if best is None or e < best[2]:
            best = (Cu, Cd, e)
    Cu, Cd, e_uhf = best
    orb = HAM.orbital_table(hi, n)
    M0 = generalized_orbitals(Cu, Cd, orb)
    model = NNBF(n_orbitals=2 * n, n_electrons=hp["n_up"] + hp["n_dn"], hidden=hidden,
                 n_layers=n_layers, jastrow=jastrow, activation=activation, layernorm=layernorm,
                 param_dtype={"f32": jax.numpy.float32, "f64": jax.numpy.float64}[dtype])
    return system, hi, H, g, model, e_uhf, M0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--no-jastrow", action="store_true")
    ap.add_argument("--activation", default="tanh", choices=["tanh", "relu", "gelu"])
    ap.add_argument("--layernorm", action="store_true")
    ap.add_argument("--lr-final", type=float, default=None, help="cosine decay of lr to this value")
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--chains", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--diag-shift", type=float, default=1e-3)
    ap.add_argument("--chunk", type=int, default=256, help="samples per forward batch (bounds GPU memory)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", choices=["f32", "f64"], default="f32",
                    help="training precision (T4 float64 is 1/32 of float32); the verifier measures in float64")
    ap.add_argument("--resume", default=None, help="msgpack of variables to start from")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--project", default=None, choices=["A1", "A2", "B1", "B2"],
                    help="optimise the zero-momentum, C4v-irrep, spin-flip-even projection of the state")
    ap.add_argument("--no-translations", action="store_true",
                    help="with --project: train with the point group (x spin flip) only; evaluate/export with all")
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    inst = json.loads(pathlib.Path(a.instance_file).read_text())
    system, hi, H, g, model, e_uhf, M0 = setup(inst, a.hidden, a.layers, not a.no_jastrow, a.seed, a.dtype,
                                                       a.activation, a.layernorm)
    n = system.n_sites
    print(f"[setup] {inst['instance_id']} devices={jax.devices()} UHF E/site {e_uhf / n:.6f}", flush=True)

    if a.project:
        lx, ly = I.lattice_dims(inst)
        if I.boundary_axes(inst) != ("P", "P") or lx != ly:
            raise SystemExit("--project needs a periodic square lattice (translations x C4v)")
        hp = I.hubbard_params(inst)
        tr = not a.no_translations
        model = Projected(base=model, perms=tuple(map(tuple, square_space_group(lx, ly, True, tr))),
                          n_up=hp["n_up"], n_dn=hp["n_dn"],
                          chars=tuple(characters(lx, ly, True, a.project, tr).tolist()))
    sampler = nk.sampler.MetropolisFermionHop(hi, graph=g, n_chains=a.chains, spin_symmetric=True)
    vs = nk.vqs.MCState(sampler, model, n_samples=a.samples, n_discard_per_chain=16,
                        chunk_size=a.chunk, seed=a.seed, sampler_seed=a.seed + 1)
    params = flax.core.unfreeze(vs.parameters)
    base = params["base"] if a.project else params
    base["M0"] = jax.numpy.asarray(M0, dtype=base["M0"].dtype)
    vs.parameters = params
    if a.resume:
        raw = flax.serialization.msgpack_restore(pathlib.Path(a.resume).read_bytes())["params"]
        if a.project and "base" not in raw:
            raw = {"base": raw}
        vs.parameters = jax.tree.map(lambda ref, v: jax.numpy.asarray(v, ref.dtype), vs.parameters, raw)
    print(f"[setup] parameters {vs.n_parameters}", flush=True)

    lr = a.lr if a.lr_final is None else optax.cosine_decay_schedule(a.lr, max(a.iters - 1, 1), a.lr_final / a.lr)
    opt = optax.sgd(lr)
    drv = nk.driver.VMC_SR(H, opt, diag_shift=a.diag_shift, variational_state=vs, use_ntk=True, mode="real")

    cfg = dict(vars(a), instance_id=inst["instance_id"], n_sites=n, e_uhf_per_site=e_uhf / n,
               n_parameters=int(vs.n_parameters))
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    best = np.inf
    for it in range(a.iters):
        drv.run(n_iter=1, show_progress=False)
        E = drv._loss_stats
        row = {"it": it, "t": time.time() - t0, "E_site": float(E.mean.real) / n,
               "err_site": float(E.error_of_mean) / n, "var_site": float(E.variance) / n,
               "R_hat": float(E.R_hat) if E.R_hat is not None else None}
        log.write(json.dumps(row) + "\n")
        log.flush()
        if it % 10 == 0:
            print(f"[it {it}] E/site {row['E_site']:.6f} +- {row['err_site']:.1e} var/site {row['var_site']:.3e} "
                  f"t {row['t']:.0f}s", flush=True)
        if (it + 1) % a.save_every == 0 or it == a.iters - 1:
            tmp = out / "state.msgpack.tmp"
            tmp.write_bytes(flax.serialization.to_bytes(vs.variables))
            tmp.replace(out / "state.msgpack")
            if row["E_site"] < best:
                best = row["E_site"]
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
