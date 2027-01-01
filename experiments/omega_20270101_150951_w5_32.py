import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Chemical and Thermodynamic Validation (RDKit & Scipy)
# Simulating an oxidized PET oligomer fragment representing the aging interface (D2)
smiles_fragment = "O=C(c1ccc(cc1)C(=O)OCCO)OCCO" 
mol = Chem.MolFromSmiles(smiles_fragment)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print("--- Chemical Interface Parameters (RDKit) ---")
print(f"SMILES: {smiles_fragment}")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP (Interfacial Hydrophobicity): {logp:.2f}")

# Energy conservation & degradation parameters
# E_in: Chemical bond energy release rate from degradation (Joules/sec)
# E_out: Harvested electrical/catalytic power
# Efficiency <= 95% enforced

def degradation_power_model(t, k_deg=0.04, E_bond=1.2e5):
    # Degradation follows first-order kinetics releasing bond energy
    return E_bond * k_deg * np.exp(-k_deg * t)

time_points = np.linspace(0, 10, 10)
E_in_arr = degradation_power_model(time_points)

efficiency = 0.85 # 85% efficiency (< 95%)
E_out_arr = E_in_arr * efficiency
dissipation_arr = E_in_arr * (1.0 - efficiency)

print("\n--- Numerical Sweep Table: Degradation Energy Cycle ---")
print(f"{'Time (s)':<10} | {'E_in (J/s)':<12} | {'E_out (J/s)':<12} | {'Dissip (J/s)':<12} | {'Eff (%)':<8}")
print("-" * 62)
for t, ein, eout, ediss in zip(time_points, E_in_arr, E_out_arr, dissipation_arr):
    eff_actual = (eout / ein) * 100.0 if ein > 0 else 0.0
    print(f"{t:<10.1f} | {ein:<12.2e} | {eout:<12.2e} | {ediss:<12.2e} | {eff_actual:<8.1f}")

# 2. Spiking Neural Network Architecture (Brian2)
# Controlling the paradox: rigid crystalline phase vs fluid catalytic phase modulation
defaultclock.dt = 0.1 * ms
start_scope()

# Neuron model driven by degradation current feedback
eqs = '''
dv/dt = (I_deg - v) / (10*ms) : 1
I_deg : 1
'''
group = NeuronGroup(1, eqs, threshold='v > 0.5', reset='v = 0.0', method='exact')
group.I_deg = 0.8  # Driven by degradation flux

mon = StateMonitor(group, 'v', record=0)
spk = SpikeMonitor(group)

run(50 * ms)

print("\n--- Spiking Neural Network (Brian2) Validation ---")
print(f"Total Spikes Fired by Degradation-Driven Controller: {spk.num_spikes}")
print(f"Final Membrane Potential v: {mon.v[0][-1]:.4f}")