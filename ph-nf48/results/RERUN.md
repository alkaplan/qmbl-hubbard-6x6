# Hubbard/square_36_P_24_4 (particle-hole mirror of the verified 6x6 12+12 state)

psi'(y) = (-1)^(sum of x-coords over occupied orbitals of 1-y) * psi(1-y); H(24+24) = H(12+12) + 48 on 6x6, U=4.

- Verifier: @ d5127395347b61d7900e420af5a0549d2fcf1c82, Python 3.13, jax[cuda12]==0.8.3, netket 3.22.4, flatbuffers==25.12.19, one H100 80GB (Modal).
- Code: alkaplan/qmbl-hubbard @ 528d91c (main, PR #53) `phmirror/ph_state.py` (+ check_ph.py, which writes state_ph.msgpack).
  `phmirror/base_state.py` is alkaplan/qmbl-hubbard-6x6 `state/state.py` (copied per phmirror/README.md; not committed in qmbl-hubbard).
- State: flax (`phmirror/ph_state.py:build_model`), params `phmirror/state_ph.msgpack` (6x6 NNBF params nested under `base`). No env vars needed.
- Claim pair: seed 21 (first sampler) + seed 24 (--second; required by the CP-AFQMC/UHF projected row at 0.14889 above the state).
  Seed 22 is the other first-sampler run (combine_first_sampler_s21_s22.json), kept for completeness.

## Scored commands (run from the bundle root, verifier tree at verifier/)
```
python -u verifier/op_verify.py score --instance-file square_36_P_24_4.json --state phmirror/ph_state.py:build_model --params phmirror/state_ph.msgpack --seed 21 --chunk-size 64 --max-hours 4 --out out/score_s21.json
python -u verifier/op_verify.py score --instance-file square_36_P_24_4.json --state phmirror/ph_state.py:build_model --params phmirror/state_ph.msgpack --seed 24 --second --chunk-size 1024 --max-hours 4 --out out/score_s24.json
python verifier/op_verify.py combine --instance-file square_36_P_24_4.json out/score_s21.json out/score_s24.json --out combine_square_36_P_24_4.json
```
For a QMBL --second rerun use --chunk-size 1024 or more: at 64 the verifier's own E_loc makes one get_conn call per sample
(max_conn 193) and the run takes ~4 h; at 1024 it took 0.81 h with bit-identical E_loc (T4 bench in MANIFEST_scored.json).
First-sampler runs took 2.8-3.0 h each at chunk 64.
