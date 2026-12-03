# qmbl-j1j2-square

Group-convolutional variational states for the spin-1/2 J1-J2 Heisenberg model on the periodic 8 x 8 and 12 x 12 square
lattices, written for [QMBL: Open Problems](https://github.com/quantum-many-body-leaderboard/open-problems) and
scored with the QMBL [verifier](https://github.com/quantum-many-body-leaderboard/verifier).

| file | what |
|---|---|
| `gcnn_sq.py` | the state, in the verifier's flax contract: `build_model(instance)` returns a module mapping x (int8, entries +-1) to log psi (complex128) |
| `train.py` | VMC optimisation with NetKet's `VMC_SR` (stochastic reconfiguration in its sample-space form) on the verifier's own Hamiltonian |
| `checkpoints/square_64_P_0.48.msgpack` | parameters for `J1J2/square_64_P_0.48` |
| `checkpoints/square_64_P_0.52.msgpack` | parameters for `J1J2/square_64_P_0.52` |
| `gcnn_sq_l4.py` | the same state with 4 layers instead of 6, used on the 12 x 12 lattice |
| `checkpoints/square_144_P_0.45.msgpack` | parameters for `J1J2/square_144_P_0.45` (entry point `gcnn_sq_l4.py:build_model`) |
| `checkpoints/square_144_P_0.52.msgpack` | parameters for `J1J2/square_144_P_0.52` (entry point `gcnn_sq_l4.py:build_model`) |
| `results/<instance>/` | training log and history, our own measurement, two verifier scores and their combination, `logpsi-check` |
| `results/square_16_P_0.48/` | the same model on the 4 x 4 lattice against exact diagonalisation (`op_verify.py ed-gate`) |

## The state

log psi(x) = GCNN(x) + i pi N_up(A). The second term is the Marshall sign of the unfrustrated model, with A the
sublattice of even x + y; the network learns the deviation from it. The network is NetKet's `GCNN` over the full
space group of the lattice (translations and C4v, 512 elements) in the trivial representation, with 6 layers of
8 feature maps, complex parameters and a complex output (164,400 parameters) on the 8 x 8 lattice, and with
4 layers of 8 feature maps (1152 group elements, 222,368 parameters) on the 12 x 12 lattice. A translation by one site maps
N_up(A) to N/2 - N_up(A), so for N/2 even the prefactor is invariant under the space group as well.

## Results

`op_verify.py score` with the verifier at 382be16, two seeds, 65,536 samples each, energies per site:

| instance | seed 1 | seed 2 | combined | listed on QMBL |
|---|---|---|---|---|
| `J1J2/square_64_P_0.48` | -0.503501(15) | -0.503507(15) | -0.503504(11) | -0.5034(4), extrapolated tensor-product state |
| `J1J2/square_64_P_0.52` | -0.494337(20) | -0.494335(23) | -0.494336(15) | -0.4941, extrapolated tensor-product state |
| `J1J2/square_144_P_0.45` | -0.509006(19) | -0.508952(20) | -0.508980(14) | -0.5088, extrapolated tensor-product state |
| `J1J2/square_144_P_0.52` | -0.491244(26) | -0.491204(25) | -0.491223(18) | -0.492, extrapolated tensor-product state |

All four are `verified: true` and every score is `qualified: true` with status `warn`. On the 8 x 8
lattice the Hill tail index of the local energy is between 1.65 and 1.96 (below 2, so the error bars may be underestimated), the split R-hat is
1.011 to 1.014, and seed 2 at J2 = 0.48 also has a `modes` warning (0.8 % of the chains at a higher log|psi|).
On the 12 x 12 lattice the Hill tail index is 2.31 to 2.72 (above 2, still a warning),
the split R-hat is 1.015 to 1.024 and every score has a `modes` warning (2 to 8 % of the chains at a log|psi|
1.1 to 1.3 above the median). Every other gate passes. On the 4 x 4 lattice at J2 = 0.48 the same model passes `ed-gate` with a relative error
of 4e-5.

## Training

J2 = 0.48: 800 steps from NetKet's default initialisation, 4096 samples per step from 1024 Metropolis chains
with exchange moves on the J1 and J2 bonds, learning rate 0.02 with cosine decay to 5 %, diagonal shift from
1e-2 to 1e-4. J2 = 0.52: 400 steps starting from the J2 = 0.48 parameters, learning rate 0.01, diagonal shift
from 1e-3 to 1e-4. One NVIDIA A100 80GB, 12.4 s per step.

12 x 12: 2048 samples per step from 1024 chains, 20 s per step. J2 = 0.45: 300 steps from the default
initialisation with the 8 x 8 schedule. J2 = 0.52: 150 steps starting from the J2 = 0.45 parameters, learning
rate 0.01, diagonal shift from 1e-3 to 1e-4; its energy is above the listed extrapolated value.

## Reproduce

```
git clone https://github.com/quantum-many-body-leaderboard/verifier && git -C verifier checkout 382be16
pip install -r verifier/requirements.txt          # plus jax[cuda12]==0.8.3 on a GPU
curl -s https://qmbl.org/api/i/J1J2/square_64_P_0.48.json -o instance.json
python train.py --verifier verifier --state gcnn_sq.py:build_model --instance-file instance.json --out run \
    --iters 800 --samples 4096 --chains 1024 --discard 4 --dense-jacobian --chunk 65536 --chunk-bwd 512
cd verifier && python op_verify.py score --instance-file ../instance.json --state ../gcnn_sq.py:build_model \
    --params ../checkpoints/square_64_P_0.48.msgpack --seed 1 --chunk-size 65536 --out score_1.json
```

## AI involvement

Written and run by an AI system (Claude Fable 5.2 in Claude Code). A person approved the compute spending and
the submission.

## Licence

Apache-2.0.
