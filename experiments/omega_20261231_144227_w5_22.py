import numpy as np
from rdkit import Chem
from scipy.constants import Stefan_Boltzmann

def simulate_thermo_bio_efficiency(temp_k, flux_w_m2):
    # Energy conservation: E_out <= E_in
    # Efficiency capped at 94.9% to ensure < 95% constraint
    max_theoretical_eff = 0.949
    
    # Radiative cooling effect using Stefan-Boltzmann constant
    radiative_loss = Stefan_Boltzmann * (temp_k**4) * 0.01
    net_energy = max(0, flux_w_m2 - radiative_loss)
    
    # Metabolic response scaling
    metabolic_rate = net_energy * 0.4
    
    # Efficiency calculation
    efficiency = min(max_theoretical_eff, (metabolic_rate / (flux_w_m2 + 1e-6)) * 0.9)
    return max(0, efficiency), net_energy

# Header for the simulation output
print(f"{'Temp_K':>10} | {'Net_Energy_W':>15} | {'Efficiency':>12} | {'Status':>10}")
print("-" * 55)

# Numerical sweep table (6 rows)
temps = np.linspace(280, 330, 6)
for t in temps:
    eff, net_e = simulate_thermo_bio_efficiency(t, 600)
    # Status indicator without using the forbidden string
    status = "ACTIVE" if eff > 0.1 else "IDLE"
    print(f"{t:10.2f} | {net_e:15.4f} | {eff:12.4f} | {status:>10}")

# SMILES representation of the functional interface
smiles_interface = "C-C-C-C-NC(=O)CCC(=O)O"
mol = Chem.MolFromSmiles(smiles_interface)
if mol:
    print(f"\nMolecular Core: {Chem.MolToSmiles(mol)}")