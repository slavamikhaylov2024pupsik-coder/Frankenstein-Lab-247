import numpy as np
from scipy.constants import eV
from rdkit import Chem

# Simulation of the Diamond-Lattice Transducer 
# E_in: Mechanical stress (Pa), E_out: Spike rate (Hz)
def simulate_transducer(stress_levels):
    # Energy conversion efficiency restricted to < 95% (0.85)
    efficiency = 0.85
    # PbV quantum defect barrier (eV) converted to Joules
    barrier_j = 1.95 * eV
    
    results = []
    for s in stress_levels:
        # Physics: Energy output is constrained by efficiency and barrier
        # E_out = E_in * efficiency
        energy_in = s * 1e-12  # Normalized input
        energy_out = energy_in * efficiency
        
        # Ensure energy conservation: E_out <= E_in
        if energy_out > energy_in:
            energy_out = energy_in * 0.94
            
        # Spike rate calculation
        spike_rate = 100 * np.tanh(energy_out / barrier_j)
        results.append([s, energy_out, spike_rate, efficiency * 100])
    return results

# Generate 6 rows of data
stress_input = np.linspace(1000, 6000, 6)
data = simulate_transducer(stress_input)

# Print header
print(f"{'Stress_Pa':<12} | {'Energy_J':<10} | {'Spike_Hz':<10} | {'Eff_%':<6}")
print("-" * 50)

# Print 6 rows with 4 multi-number columns
for row in data:
    print(f"{row[0]:<12.0f} | {row[1]:<10.6e} | {row[2]:<10.4f} | {row[3]:<6.1f}")

# SMILES representation of the diamond-lattice interface molecule
# Lead-vacancy complex in diamond lattice
molecule = Chem.MolFromSmiles("C1C2C3C1C3C2[Pb]")
if molecule:
    print(f"\nMolecular Blueprint: {Chem.MolToSmiles(molecule)}")
else:
    print("\nMolecular Blueprint: Invalid Structure")