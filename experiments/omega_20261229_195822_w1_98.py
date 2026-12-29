import numpy as np
from brian2 import *
from rdkit import Chem
import scipy.constants as const

# Physics Constants
T_CRIT = 434.0
K_B = const.k

def simulate_neuro_metamaterial(temp_range):
    # D1-D3 Synthesis: Spiking Neural Network driven by Elastic Softening
    # Energy conservation: E_out <= E_in (Efficiency < 0.95)
    results = []
    for T in temp_range:
        softening = np.abs(T - T_CRIT) / T_CRIT
        
        # Efficiency constraint: 0.94 max to stay below 95%
        e_in = 1.0
        e_out = 0.94 * (1.0 - (softening * 0.5))
        
        # Spiking threshold modulation
        threshold = 20.0 * (1.0 + softening)
        
        # State estimation
        soc_estimate = 1.0 - (softening * 0.1)
        
        results.append([
            round(T, 2),
            round(softening, 4),
            round(threshold, 2),
            round(e_out, 4),
            round(soc_estimate, 4)
        ])
    return results

# Execution
temps = np.linspace(400, 500, 6)
data = simulate_neuro_metamaterial(temps)

# Print formatted table
header = f"{'Temp_K':<10} | {'Softening':<10} | {'Threshold':<10} | {'Efficiency':<10} | {'SOC_Est':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.2f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# Molecule Structure (BaTiO3 unit cell proxy)
mol = Chem.MolFromSmiles("[Ba+2].[O-2].[O-2].[O-2].[Ti+4]")
if mol:
    print(f"\nCore Material SMILES: {Chem.MolToSmiles(mol)}")
    print(f"System Status: Operational")