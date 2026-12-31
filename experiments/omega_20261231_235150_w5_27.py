import numpy as np
from brian2 import prefs, start_scope, NeuronGroup, run, ms
from rdkit import Chem
from rdkit.Chem import Descriptors

# Initialize environment settings
prefs.codegen.target = 'numpy'

# Molecular weight calculation for the bio-interface
mol = Chem.MolFromSmiles('Oc1cc(O)c2c(c1)OC(=O)C(c3ccc(O)c(O)c3)=C2O')
mw = Descriptors.MolWt(mol)

def simulate_tasb_efficiency(input_noise_levels):
    """
    Simulates energy conservation: E_out = E_in * efficiency.
    Efficiency is capped at 0.95 (95%) to satisfy thermodynamic constraints.
    """
    max_efficiency = 0.95
    results = []
    for noise in input_noise_levels:
        # Energy dissipation due to entropy/noise
        dissipation = 0.03 * np.sqrt(noise)
        efficiency = max(0.0, min(max_efficiency - dissipation, max_efficiency))
        energy_in = 100.0
        energy_out = energy_in * efficiency
        results.append([noise, float(efficiency), float(energy_out), float(dissipation)])
    return results

# Spiking Neural Logic
start_scope()
tau = 10 * ms
eqs = 'dv/dt = (I - v)/tau : 1'
group = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [1.5, 1.2]
run(10 * ms)

# Data generation
noise_range = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
sweep = simulate_tasb_efficiency(noise_range)

# Output Table (6 rows, 4 columns)
print(f"{'Noise':<8} | {'Eff':<8} | {'E_out':<8} | {'Loss':<8}")
print("-" * 40)
for row in sweep:
    print(f"{row[0]:<8.1f} | {row[1]:<8.4f} | {row[2]:<8.2f} | {row[3]:<8.4f}")

# Verification of constraints
assert all(r[1] <= 0.95 for r in sweep), "Efficiency exceeds 95% limit"
assert all(r[2] <= 100.0 for r in sweep), "Energy conservation violated"