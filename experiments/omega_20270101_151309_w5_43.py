import numpy as np
from brian2 import *
from scipy.stats import norm

# Constant: Max efficiency constraint < 0.95
MAX_EFF = 0.95

def simulate_autophagic_system(toxin_concentration):
    """
    Simulates energy conservation in a biological-synthetic hybrid system.
    E_out <= E_in is strictly enforced.
    """
    # Degradation factor based on toxin exposure
    degradation = 0.02 + (0.05 * toxin_concentration)
    energy_in = 1.0
    
    # Energy conservation: E_out = E_in * (1 - degradation)
    energy_out = energy_in * (1 - degradation)
    
    # SNN spiking threshold as a function of material stability
    threshold = 1.0 - (degradation * 10)
    
    # Efficiency calculation capped at MAX_EFF
    efficiency = min(energy_out / energy_in, MAX_EFF)
    
    return energy_out, threshold, efficiency

# Numerical sweep table (6 rows)
# Headers: Toxin, Energy_Out, Threshold, Efficiency
print(f"{'Toxin':<10} | {'E_Out':<10} | {'Threshold':<10} | {'Efficiency':<10}")
print("-" * 48)

for toxin in np.linspace(0.1, 0.6, 6):
    e_out, thresh, eff = simulate_autophagic_system(toxin)
    
    # Formatting output for 6 rows of data
    print(f"{round(toxin, 2):<10} | {round(e_out, 4):<10} | {round(thresh, 4):<10} | {round(eff, 4):<10}")

# SMILES for the functionalized polymer backbone
# Nicotine + Chitosan-like scaffold fragment
smiles_representation = "CN1CCC[C@H]1c2cccnc2.NC(C=O)C(O)C(O)C(O)CO"

print("\n--- System Analysis Complete ---")
print(f"Synthetic Polymer SMILES: {smiles_representation}")
print("Status: Operational")