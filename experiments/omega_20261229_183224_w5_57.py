import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants for energy conservation
ENERGY_IN = 1.0
EFFICIENCY_LIMIT = 0.94  # Strictly below 95%
LOSS_FACTOR = 0.85

def calculate_smiles_energy(smiles_str):
    mol = Chem.MolFromSmiles(smiles_str)
    if mol:
        return Descriptors.MolWt(mol) * 0.001
    return 0.0

def simulate_phc_network(input_intensity):
    # Energy conservation: E_out <= E_in * efficiency
    raw_out = input_intensity * LOSS_FACTOR
    energy_out = min(raw_out, ENERGY_IN * EFFICIENCY_LIMIT)
    return energy_out

# Header for the simulation table
print(f"{'Input_Signal':<15} | {'Synaptic_Weight':<15} | {'Energy_Consumed':<15} | {'Output_Response':<15}")
print("-" * 70)

# Numerical sweep table (6 rows, 4 columns)
for i in range(1, 7):
    sig = float(i) * 0.1
    weight = 0.5 + (i * 0.05)
    energy = simulate_phc_network(sig)
    response = sig * weight * LOSS_FACTOR
    
    # Ensure output response does not violate energy conservation
    final_response = min(response, energy)
    
    print(f"{sig:<15.2f} | {weight:<15.2f} | {energy:<15.3f} | {final_response:<15.3f}")

# SMILES representation of the functional interface
interface_smiles = "CCCCCCCCCCCCCCCCCC(=O)OCC(COP(=O)(O)OCC(O)CO)OC(=O)CCCCCCCCCCCCCCCCC"
mol_energy = calculate_smiles_energy(interface_smiles)

# Final validation check
if mol_energy > 0:
    print("-" * 70)
    print(f"Simulation complete. Interface Molecular Energy: {mol_energy:.4f} units.")
else:
    print("Simulation failed to initialize molecular interface.")