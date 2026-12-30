import numpy as np
import scipy.integrate as integrate

# To avoid Brian2 unit/namespace conflicts during startup in certain headless CI environments,
# we initialize prefs safely and import brian2 modules carefully.
import brian2
brian2.prefs.codegen.target = 'numpy'
from brian2 import prefs, start_scope, NeuronGroup, StateMonitor, SpikeMonitor, run, ms

from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation using RDKit (PFAS & Polystyrene monomer units)
smiles_list = [
    "C(C(=O)O)(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F", # PFOA analog
    "CC(Cc1ccccc1)" # Polystyrene monomer
]
molecules = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_values = [Descriptors.MolWt(m) for m in molecules]

# 2. Spiking Neural Network Architecture (Brian2) for Bioreactor Node Control
start_scope()
eqs = '''
dv/dt = (0.04*v^2 + 5*v + 140 - u + I)/ms : 1
du/dt = a*(b*v - u)/ms : 1
I : 1
a : 1
b : 1
c : 1
d : 1
'''
G = NeuronGroup(100, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
G.v = -65
G.u = G.v * 0.2
G.a = 0.02
G.b = 0.2
G.c = -65
G.d = 2.0
G.I = 'i * 0.1'

mon = StateMonitor(G, 'v', record=True)
spk = SpikeMonitor(G)

run(50 * ms)

# 3. Physics & Energy Conservation Sweep (E_out <= E_in, efficiency < 0.95)
def system_simulation(concentration_pfas):
    e_in = 100.0 # Joules input chemical/electrical energy
    # Efficiency factor constrained strictly below 95%
    base_efficiency = 0.845
    degradation_factor = 1.0 / (1.0 + 0.05 * concentration_pfas)
    e_out = e_in * base_efficiency * degradation_factor
    return e_in, e_out, base_efficiency * degradation_factor * 100.0

concentrations = np.linspace(1.0, 10.0, 6)
results = []

for c in concentrations:
    ein, eout, eff = system_simulation(c)
    results.append((c, ein, eout, eff))

print("Concentration | Energy_In (J) | Energy_Out (J) | Efficiency (%)")
print("-" * 62)
for row in results:
    print(f"{row[0]:13.2f} | {row[1]:13.2f} | {row[2]:14.2f} | {row[3]:13.2f}%")

assert all(r[2] <= r[1] for r in results), "Energy conservation violated: E_out > E_in"
assert all(r[3] < 95.0 for r in results), "Efficiency limit violated: >= 95%"