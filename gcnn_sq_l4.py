# Group-convolutional state for the J1-J2 model on the periodic L x L square lattice. Apache-2.0.
# QMBL verifier contract (flax): build_model(instance) returns a module whose __call__(x) takes
# x int8 (batch, N), entries +-1, and returns log psi complex128 (batch,).
# log psi = GCNN(x) + i pi N_up(A): the Marshall sign of the unfrustrated model is a fixed prefactor and the
# network learns the deviation from it. A is the sublattice with x + y even in NetKet's Square(L, pbc=True),
# whose site order (i = x L + y) is the verifier's. A translation by one site maps N_up(A) to N/2 - N_up(A),
# so for N/2 even the prefactor is invariant under the space group and the state stays in the trivial irrep.
import flax.linen as nn
import jax.numpy as jnp
import netket as nk
import numpy as np

LAYERS = 4
FEATURES = 8


class MarshallGCNN(nn.Module):
    L: int
    equal_amplitudes: bool = False

    def setup(self):
        graph = nk.graph.Square(self.L, pbc=True)
        self.net = nk.models.GCNN(symmetries=graph, layers=LAYERS, features=FEATURES, mode="fft",
                                  complex_output=True, param_dtype=complex,
                                  equal_amplitudes=self.equal_amplitudes)
        xy = np.rint(graph.positions).astype(int)
        self.sub_a = tuple(bool(v) for v in (xy.sum(axis=1) % 2 == 0))

    def __call__(self, x):
        n_up_a = jnp.sum(jnp.where(jnp.asarray(self.sub_a), (1 + x) // 2, 0), axis=-1)
        return self.net(x) + 1j * jnp.pi * n_up_a


def build_model(instance, equal_amplitudes=False):
    L = int(round(int(instance["n_sites"]) ** 0.5))
    if L * L != int(instance["n_sites"]) or instance["lattice"] != "square" or (L * L // 2) % 2:
        raise ValueError("written for the L x L square lattice with N/2 even")
    return MarshallGCNN(L=L, equal_amplitudes=equal_amplitudes)
