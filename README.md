# NNBF + B1 projection for QMBL Hubbard/square_36_P_12_4

A variational state for the 6x6 periodic Hubbard model at U = 4 with 12 + 12 electrons (QMBL Open Problems
instance `Hubbard/square_36_P_12_4`), and the code that trained and measured it.

**State.** A neural-network backflow (NNBF) Slater determinant with a density Jastrow,
`log psi(x) = log det [M0 + MLP(x)][occ(x)] + n.V.n / 2`, using generalized orbitals initialised from
unrestricted Hartree-Fock and a tanh MLP of width 256 (465,808 parameters). The state is projected onto
zero momentum, the B1 irrep of C4v and spin-flip-even states, summing over all 576 symmetry operations
with fermionic reordering signs (`qmblhub/symmetry.py`).

**Verifier results** (QMBL verifier v1.12, one H100, 131072 samples each, state_hash `9437013a343bdf40`):

| measurement | E/site |
|---|---|
| seed 1, default sampler | -1.18476601(2.8e-5) |
| seed 2, `--second` | -1.18478845(2.7e-5) |
| `combine` | -1.18477752(1.95e-5) |

The previous best variational energy was VAFQMC -1.1834(1). The score cards, logs and `combine` output are in `state/`.

## Files

- `state/state.py`, `state/state.msgpack`: the self-contained verifier state (`state.py:build_model`, flax) and its parameters.
- `qmblhub/`: the model (`models.py`), symmetry projection (`symmetry.py`), UHF (`meanfield.py`) and a JAX Hubbard local energy (`hubbard_jax.py`).
- `train.py`: VMC with stochastic reconfiguration (NetKet `VMC_SR`, NTK form) against the verifier's Hamiltonian, with `--project B1` for the projected state.
- `export_state.py`: writes `state.py` for a training run.
- `scripts/energy.py`, `scripts/sector_weights.py`, `scripts/logpsi_configs.py`: energy check, symmetry-sector weights, and configurations for `op_verify.py logpsi-check`.

## Reproduce

```bash
git clone https://github.com/quantum-many-body-leaderboard/verifier ../verifier
uv venv -p 3.13 .venv && . .venv/bin/activate
uv pip install -r ../verifier/requirements.txt "jax[cuda12]==0.8.3"

# unprojected state (we ran ~650 steps over three resumed runs, lr 2e-2 -> 1e-3)
python train.py --instance-file instances/Hubbard/square_36_P_12_4.json --out runs/base --hidden 256 \
    --samples 4096 --chains 1024 --iters 650 --lr 0.02 --lr-final 0.001 --chunk 512
# B1-projected fine-tune (115 steps on one H100)
python train.py --instance-file instances/Hubbard/square_36_P_12_4.json --out runs/b1 --hidden 256 \
    --samples 2048 --chains 128 --iters 400 --lr 0.003 --lr-final 0.0005 --chunk 16 --project B1 \
    --resume runs/base/state.msgpack
python export_state.py runs/b1

python ../verifier/op_verify.py score --instance-file instances/Hubbard/square_36_P_12_4.json \
    --state state/state.py:build_model --params state/state.msgpack --seed 1 --chunk-size 64 --out score_1.json
```

The code was written, and the state trained and measured, by Devin (Cognition AI). Alex Kaplan set the goal and approved the release.

Licence: Apache-2.0 (code and checkpoint).

## Particle-hole mirror for `Hubbard/square_36_P_24_4`

[`ph-nf48/`](ph-nf48) maps the state above onto the 24 + 24 instance by particle-hole symmetry
(`H(24+24) = H(12+12) + 48`): verifier `combine` 0.14858133(2.07e-5)/site. See `ph-nf48/README.md`.
