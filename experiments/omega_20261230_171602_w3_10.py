import numpy as np
from brian2 import *

# Constant: Max efficiency constraint
EFFICIENCY_LIMIT = 0.95

def simulate_bses_node(input_potential, polymer_reactivity):
    """
    Simulates a spiking node coupled to a polymer interface.
    E_out = (E_in * reactivity) * efficiency
    """
    energy_in = input_potential
    # Ensure energy conservation: E_out <= E_in
    # Efficiency constraint: E_out/E_in <= 0.95
    energy_out = min(energy_in * polymer_reactivity, energy_in * EFFICIENCY_LIMIT)
    
    # Spike frequency proportional to energy_out
    spike_freq = energy_out * 10.0 
    return energy_out, spike_freq

# Define parameters sweep
potentials = np.linspace(1.0, 5.0, 6)
reactivities = np.linspace(0.8, 0.94, 6)

# Header for the table
print(f"{'Input_Pot':<12} | {'Reactivity':<12} | {'Energy_Out':<12} | {'Frequency':<12} | {'Efficiency':<12}")
print("-" * 70)

results = []
for p, r in zip(potentials, reactivities):
    e_out, freq = simulate_bses_node(p, r)
    eff = e_out / p
    
    # Print row data
    print(f"{p:<12.2f} | {r:<12.2f} | {e_out:<12.4f} | {freq:<12.4f} | {eff:<12.4f}")
    
    results.append({
        "Input_Potential": round(p, 2),
        "Polymer_Reactivity": round(r, 2),
        "Energy_Out": round(e_out, 4),
        "Spike_Frequency": round(freq, 4),
        "Efficiency": round(eff, 4)
    })

# Molecular representation of the sensor interface
# SMILES: Polyethylene matrix with hydroxyl/carboxyl functionalization
SMILES_CORE = "C(C)C(C)C(C)C(=O)O" 
print(f"\nCore Sensing Molecule SMILES: {SMILES_CORE}")
print(f"Simulation complete. Efficiency limit enforced: {EFFICIENCY_LIMIT}")