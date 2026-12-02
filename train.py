# VMC training of a flax state on a QMBL spin instance, with the verifier's own Hamiltonian. Apache-2.0.
#
#   python train.py --verifier ../verifier --state gcnn.py:build_model --out run \
#       (--instance-file I.json | --small triangular:4x4:P:0.125) [--iters 2000] [--init p.msgpack]
import argparse, json, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--instance-file")
g.add_argument("--small", help="a small-system spec of the verifier's ed-gate")
ap.add_argument("--verifier", required=True)
ap.add_argument("--state", required=True, help="file.py:build_model")
ap.add_argument("--out", required=True)
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--samples", type=int, default=4096)
ap.add_argument("--chains", type=int, default=1024)
ap.add_argument("--discard", type=int, default=16, help="sweeps discarded per chain at every step")
ap.add_argument("--lr", type=float, default=0.02)
ap.add_argument("--shift0", type=float, default=1e-2)
ap.add_argument("--shift1", type=float, default=1e-4)
ap.add_argument("--chunk", type=int, default=None)
ap.add_argument("--chunk-bwd", type=int, default=None, help="samples per chunk in the jacobian of SR")
ap.add_argument("--dense-jacobian", action="store_true", help="store the jacobian instead of the lazy NTK")
ap.add_argument("--init", default=None)
ap.add_argument("--phase-iters", type=int, default=0,
                help="first train the phases alone for this many steps")
ap.add_argument("--phase-kwarg", default="equal_amplitudes",
                help="keyword of build_model that gives the equal-amplitude model")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import flax, optax
import netket as nk

sys.path.insert(0, str(Path(a.verifier).resolve()))
from qrec_verify import hamiltonians as Hm, instance as I, score as SC

if a.small:
    inst, system = SC.small_system(a.small)
else:
    inst = json.load(open(a.instance_file))
    system = Hm.build(inst)
n = system.n_sites
div = I.per_site_divisor(inst)

model = SC.build_model(a.state, inst)
L = int(round(n ** 0.5))                            # the model's lattice must be the verifier's
mine = {"triangular": lambda: nk.graph.Triangular(extent=[L, L], pbc=True),
        "square": lambda: nk.graph.Square(L, pbc=True)}[inst["lattice"]]()
theirs = {tuple(sorted(e)) for e in system.graph.edges()}
assert {tuple(sorted(e)) for e in mine.edges()} == theirs, "NetKet's bonds differ from the verifier's"

sampler = nk.sampler.MetropolisExchange(system.hilbert, graph=SC.j1j2_exchange_graph(system), d_max=2,
                                        n_chains=a.chains, sweep_size=n)
vs = nk.vqs.MCState(sampler, model, n_samples=a.samples, n_discard_per_chain=a.discard, seed=a.seed,
                    chunk_size=a.chunk)
if a.init:
    vs.variables = flax.serialization.from_bytes(vs.variables, Path(a.init).read_bytes())
print(f"{inst['instance_id']}: N={n} parameters={vs.n_parameters} per-site divisor={div}", flush=True)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
hist, t0 = [], time.time()


def save(state):
    (out / "params.msgpack").write_bytes(flax.serialization.to_bytes(state.variables))
    json.dump(hist, open(out / "history.json", "w"))


def run(state, iters, lr, shift, tag):
    driver = nk.driver.VMC_SR(system.hamiltonian, optax.sgd(lr), diag_shift=shift, variational_state=state,
                               chunk_size_bwd=a.chunk_bwd, on_the_fly=False if a.dense_jacobian else None)

    def callback(step, log, drv):
        e = log["Energy"]
        hist.append({"stage": tag, "it": step, "E": float(e.mean.real) / div, "sigma": float(e.error_of_mean) / div,
                     "var": float(e.variance) / div ** 2, "rhat": float(e.R_hat),
                     "acc": float(state.sampler_state.acceptance)})
        if step % 25 == 0:
            h = hist[-1]
            print(f"{tag} it {step:5d}  E/site {h['E']:.6f} +- {h['sigma']:.1e}  var {h['var']:.2e}  "
                  f"rhat {h['rhat']:.3f}  acc {h['acc']:.2f}  {time.time()-t0:.0f}s", flush=True)
        if step % 100 == 0:
            save(state)
        return True

    driver.run(iters, callback=callback, show_progress=False)
    save(state)


if a.phase_iters:
    # With amplitudes free from the start the state collapses onto classical configurations (acceptance -> 0)
    # before it learns any sign structure, so the phases are trained first at equal amplitudes.
    phase_model = SC.load_callable(a.state)(inst, **{a.phase_kwarg: True})
    vp = nk.vqs.MCState(sampler, phase_model, n_samples=a.samples, n_discard_per_chain=a.discard, seed=a.seed,
                        chunk_size=a.chunk)
    vp.variables = vs.variables
    run(vp, a.phase_iters, a.lr, a.shift0, "phase")
    vs.variables = vp.variables

run(vs, a.iters, optax.cosine_decay_schedule(a.lr, a.iters, alpha=0.05),
    optax.exponential_decay(a.shift0, a.iters, a.shift1 / a.shift0), "full")

vs.n_samples = 16 * a.samples
e = vs.expect(system.hamiltonian)
res = {"instance": inst["instance_id"], "energy_per_site": float(e.mean.real) / div,
       "sigma_per_site": float(e.error_of_mean) / div, "variance": float(e.variance) / div ** 2,
       "rhat": float(e.R_hat), "samples": int(vs.n_samples), "parameters": int(vs.n_parameters)}
json.dump(res, open(out / "measure.json", "w"), indent=1)
print(json.dumps(res), flush=True)
