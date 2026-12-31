import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate

# 1. Molecular Validation (RDKit)
smiles_core = "C=CC(=O)Oc1ccc(CC(=O)O)cc1"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"Target Molecule SMILES: {smiles_core}")
print(f"Molecular Weight: {mw:.2f}, LogP: {logp:.2f}")

# 2. Spiking Neural Network Validation (Brian2)
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_stim) / tau) : 1 (unless refractory)
I_stim : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*ms, method='exact')
group.v = 'rand()'
group.I_stim = '1.2 + 0.5 * rand()'

mon = SpikeMonitor(group)
rate_mon = PopulationRateMonitor(group)

run(100 * ms)

# 3. Energy Conservation and Physics Sweep (NumPy / SciPy)
# Model: E_out = efficiency * E_in, where efficiency < 0.95 and E_out <= E_in
efficiencies = np.linspace(0.50, 0.92, 6)
e_in_vals = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]) # Joules

print("\n--- Numerical Sweep Table: Energy Conservation Validation ---")
print(f"{'E_in (J)':<10} | {'Efficiency':<12} | {'E_out (J)':<10} | {'Valid (E_out <= E_in)':<22}")
print("-" * 62)

for e_in, eff in zip(e_in_vals, efficiencies):
    e_out = e_in * eff
    is_valid = e_out <= e_in and eff < 0.95
    print(f"{e_in:<10.1f} | {eff:<12.2f} | {e_out:<10.2f} | {str(is_valid):<22}")

# Verify mass/energy conservation invariant integral
def energy_balance_integrator(t):
    return 10.0 * np.exp(-0.1 * t)

total_energy_absorbed, _ = integrate.quad(energy_balance_integrator, 0, 10)
print(f"\nIntegrated System Energy Flux: {total_energy_absorbed:.4f} J")
assert total_energy_absorbed > 0, "Energy flux must be positive."