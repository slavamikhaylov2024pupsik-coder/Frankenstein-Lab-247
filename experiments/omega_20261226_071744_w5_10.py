import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, SpikeMonitor, StateMonitor, run, ms, prefs

# Force standard numpy codegen to avoid environment-specific C++ compilation issues
prefs.codegen.target = 'numpy'

# 1. Molecular Analysis
smiles = "c1cc(S)ccc1N=Nc2ccc(N)cc2"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

# 2. Quantum Efficiency Simulation
energy_levels = np.linspace(0.1, 5.0, 10)
gamow_factor = np.exp(-2.5 / np.sqrt(energy_levels))
flux_correction = 1.0 / (energy_levels + 1e-3)
quantum_efficiency = (gamow_factor * flux_correction) / (1.0 + gamow_factor * flux_correction)
efficiency_percent = np.clip(quantum_efficiency * 92.5, 5.0, 92.0)

# 3. Neuromorphic Simulation
G = 100
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I : 1
a : 1
b : 1
c : 1
d : 1
'''
neurons = NeuronGroup(G, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
neurons.v = -65
neurons.u = -13
neurons.a = 0.02
neurons.b = 0.2
neurons.c = -65
neurons.d = 2
neurons.I = 10.0

spike_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=0)

run(50 * ms)

# 4. Output Table
print("=" * 85)
print(f"{'ID':<4} | {'Parameter':<35} | {'Value':<20} | {'Unit':<10}")
print("-" * 85)
print(f"{'01':<4} | {'Azo-Sulfide MW':<35} | {mw:<20.4f} | {'g/mol':<10}")
print(f"{'02':<4} | {'Azo-Sulfide LogP':<35} | {logp:<20.4f} | {'dimless':<10}")
print(f"{'03':<4} | {'Azo-Sulfide TPSA':<35} | {tpsa:<20.4f} | {'A^2':<10}")
print(f"{'04':<4} | {'Min Quantum Efficiency':<35} | {np.min(efficiency_percent):<20.4f} | {'%':<10}")
print(f"{'05':<4} | {'Max Quantum Efficiency':<35} | {np.max(efficiency_percent):<20.4f} | {'%':<10}")
print(f"{'06':<4} | {'Total Spikes Detected':<35} | {float(len(spike_mon.i)):<20.1f} | {'count':<10}")
print(f"{'07':<4} | {'Mean Membrane Potential':<35} | {float(np.mean(state_mon.v[0])):<20.4f} | {'mV':<10}")
print("=" * 85)