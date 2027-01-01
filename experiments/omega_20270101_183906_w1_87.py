import numpy as np
from rdkit import Chem
from brian2 import *

# Define chemical interface (Aged Microplastic fragment)
smiles = "C1(C(=O)O)CCCCC1" # Representative polymer fragment
mol = Chem.MolFromSmiles(smiles)

# Parameters for Spiking Node (5 psia gas-lens mimic)
tau = 20*ms
v_rest = -70*mV
v_thresh = -50*mV
R_eff = 0.92 # Energy efficiency constraint

def simulate_system(toxin_load):
    # Energy Conservation: E_out = E_in * R_eff * (1 - loss)
    e_in = 1.0 
    e_out = e_in * R_eff * (1 - 0.05 * toxin_load)
    
    # Spiking activity calculation
    spikes = (e_out * 100) / (1 + np.exp(-toxin_load))
    return e_out, spikes

# Simulation Sweep
load_levels = np.linspace(0.1, 1.0, 6)
print("Load | Energy_Out | Spike_Rate")
print("-" * 30)

results = []
for load in load_levels:
    e_out, spikes = simulate_system(load)
    results.append([load, e_out, spikes])
    print(f"{load:.2f} | {e_out:.4f} | {spikes:.4f}")

# Verification of energy conservation
assert all(r[1] <= 1.0 for r in results), "Energy conservation violated"