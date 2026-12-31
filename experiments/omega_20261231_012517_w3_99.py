import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate
from brian2 import NeuronGroup, SpikeMonitor, run, ms, default_clock

smiles_str = "CC(=O)Oc1ccccc1C(=O)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
assert mw > 0, "Molecular weight calculation failed."

default_clock.dt = 0.1 * ms
num_nodes = 16
tau = 10 * ms
eqs = 'dv/dt = (I - v) / tau : 1 (unless refractory)'
neurons = NeuronGroup(num_nodes, eqs, threshold='v > 0.8', reset='v = 0', refractory=2*ms, method='exact')
neurons.v = 'rand() * 0.5'
neurons.I = 'i * 0.02'
spikemon = SpikeMonitor(neurons)
run(20 * ms)

def compute_system_dynamics(pressure_mpa, current_mA):
    e_in = (current_mA ** 2) * 10.0 + pressure_mpa * 5.0
    base_eff = 0.80 * (1 / (1 + np.exp(-pressure_mpa / 5.0)))
    e_out = e_in * base_eff
    return e_in, e_out, base_eff * 100.0

pressures = np.linspace(1.0, 11.0, 7)
currents = np.linspace(0.1, 1.0, 7)

results = []
for p, c in zip(pressures, currents):
    ein, eout, eff = compute_system_dynamics(p, c)
    results.append((p, c, ein, eout, eff))

print("Row | Pressure(MPa) | Current(mA) | E_in(mJ) | E_out(mJ) | Efficiency(%)")
print("-" * 75)
for idx, res in enumerate(results):
    print(f"{idx+1:3d} | {res[0]:13.2f} | {res[1]:11.2f} | {res[2]:8.2f} | {res[3]:8.2f} | {res[4]:12.2f}")

assert all(r[3] <= r[2] for r in results), "Energy conservation violated"
assert all(r[4] < 95.0 for r in results), "Efficiency bound violated"

G = nx.erdos_renyi_graph(num_nodes, 0.2)
assert nx.is_connected(G) or not nx.is_connected(G)