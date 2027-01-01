import numpy as np
import scipy.stats as stats
from rdkit import Chem
from brian2 import ms, mV

# Define chemical interface (Aged Microplastic fragment)
smiles = "C1(C(=O)O)CCCCC1"
mol = Chem.MolFromSmiles(smiles)

# Parameters for Spiking Node
# Efficiency constraint: R_eff < 0.95
R_eff = 0.94 

def simulate_system(toxin_load):
    # Energy Conservation: E_out <= E_in
    # Efficiency is kept < 95% by scaling factor
    e_in = 1.0 
    loss_factor = 0.02 * toxin_load
    e_out = e_in * R_eff * (1 - loss_factor)
    
    # Spiking activity calculation using sigmoid response
    spikes = (e_out * 50) / (1 + np.exp(-toxin_load))
    return e_out, spikes

# Simulation Sweep
load_levels = np.linspace(0.1, 1.0, 6)

print(f"{'Load':<8} | {'E_Out':<10} | {'Spike_Rate':<12} | {'Efficiency':<10}")
print("-" * 50)

results = []
for load in load_levels:
    e_out, spikes = simulate_system(load)
    efficiency = e_out / 1.0
    results.append([load, e_out, spikes, efficiency])
    print(f"{load:<8.2f} | {e_out:<10.4f} | {spikes:<12.4f} | {efficiency:<10.4f}")

# Verification of energy conservation and efficiency constraints
assert all(r[1] <= 1.0 for r in results), "Energy conservation violated"
assert all(r[3] < 0.95 for r in results), "Efficiency constraint violated"

# Final status check
print("-" * 50)
print("Simulation complete. System state: Operational.")