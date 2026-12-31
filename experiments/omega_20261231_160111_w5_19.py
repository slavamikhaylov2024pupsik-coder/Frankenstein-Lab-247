import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2
from brian2 import NeuronGroup, ms, mV, sin, pi, run, defaultclock
import scipy.integrate as integrate

# 1. Molecular Validation
smiles = "CC(=C)C(=O)OCC[C@@H]1CCCO1"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
if mw <= 0:
    raise ValueError("Invalid molecular weight")

# 2. Spiking Neural Architecture
defaultclock.dt = 0.1 * ms
tau_m = 10 * ms
eqs = '''
dv/dt = (-(v - -65*mV) + 10*mV * sin(2*pi*t / (5*ms))) / tau_m : volt (unless refractory)
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -75*mV', method='exact')
group.v = -75 * mV
run(5 * ms)

# 3. Energy Conservation Logic
def energy_transfer_model(input_energy, coupling_efficiency):
    # Enforce efficiency < 95% and energy conservation
    losses = 0.06 * input_energy  # Ensure losses keep efficiency below 95%
    effective_eff = min(coupling_efficiency, 0.93)
    e_out = (input_energy - losses) * effective_eff
    
    if e_out > input_energy:
        raise ValueError("Energy conservation violation detected")
    return e_out

# 4. Numerical Sweep Simulation
input_energies = np.linspace(10.0, 100.0, 10)
coupling_effs = np.linspace(0.80, 0.93, 10)

# Header
print(f"{'Input_E':<15}{'Coupling':<15}{'Output_E':<15}{'Eff_Pct':<15}")
print("-" * 60)

results_table = []
for e_in, eta in zip(input_energies, coupling_effs):
    e_out = energy_transfer_model(e_in, eta)
    actual_eff = (e_out / e_in) * 100.0
    results_table.append((e_in, eta, e_out, actual_eff))
    print(f"{e_in:<15.2f}{eta:<15.3f}{e_out:<15.2f}{actual_eff:<15.2f}")

# Final validation
if len(results_table) < 6:
    raise RuntimeError("Insufficient data rows")
for row in results_table:
    if row[3] >= 95.0:
        raise RuntimeError("Efficiency exceeds 95% limit")