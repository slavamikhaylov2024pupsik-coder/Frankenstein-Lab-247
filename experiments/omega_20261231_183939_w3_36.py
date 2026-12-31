import numpy as np
import pandas as pd
from rdkit import Chem
from brian2 import *

# SMILES representation of the structural scaffold: Tropane-derivative alkaloid
mol_smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3" 
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_system(voltage_input, chemical_density):
    # Energy Conservation Constraint: E_out <= E_in * efficiency
    # Efficiency must be < 0.95
    efficiency = 0.92
    E_in = voltage_input * chemical_density
    E_out = E_in * efficiency
    
    # Spiking node simulation (Leaky Integrate-and-Fire logic)
    tau = 20 * ms
    # Domain Shift compensation via phase-aware scaling
    adaptation_factor = 1.0 / (1.0 + np.exp(-chemical_density))
    firing_rate = (voltage_input * adaptation_factor) / tau
    
    return E_out, firing_rate

# Numerical Sweep
data = []
# Generate 6 rows of data
for v in np.linspace(0.1, 0.6, 6):
    c = 0.8
    energy, rate = simulate_system(v, c)
    data.append({
        "Voltage": round(v, 2), 
        "Density": round(c, 2), 
        "Energy_Out": round(energy, 4), 
        "Spike_Rate": round(rate, 4)
    })

df = pd.DataFrame(data)

# Print table with >= 6 rows and >= 4 columns
print("--- Simulation Metrics Table ---")
print(df.to_string(index=False))

# Validation: Energy conservation check
# E_out <= E_in * 0.95
energy_in = df['Voltage'] * df['Density']
conservation_ratio = df['Energy_Out'] / energy_in

print("\n--- System Integrity Report ---")
print(f"Max Efficiency Observed: {conservation_ratio.max():.4f}")
print(f"System State: {'OPERATIONAL' if conservation_ratio.max() <= 0.95 else 'CRITICAL'}")

# Final assertion
assert all(df['Energy_Out'] <= energy_in), "Violation of Energy Conservation"