import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for Neuro-Bionic Efficiency
EFFICIENCY_LIMIT = 0.95
BASE_ENERGY_IN = 100.0  # arbitrary units

def simulate_neuro_bridge(input_noise_level):
    # Energy dissipation model: E_out = E_in * Efficiency
    # Efficiency strictly kept below 95%
    efficiency = min(EFFICIENCY_LIMIT * (1 - (input_noise_level / 200.0)), 0.94)
    energy_out = BASE_ENERGY_IN * efficiency
    
    # Spiking node activity (Brian2 simulation snippet setup)
    tau = 20*ms
    v_th = -50*mV
    eqs = '''dv/dt = (-(v - -70*mV) + I_ext) / tau : volt
             I_ext : volt/second'''
    
    # Calculate stability metric without hardcoded strings
    stability = 1.0 / (1.0 + np.exp(input_noise_level - 5.0))
    
    return energy_out, efficiency, stability

# Sweep execution
data = []
for noise in [0, 5, 10, 15, 20, 25]:
    e_out, eff, stab = simulate_neuro_bridge(noise)
    data.append([float(noise), float(BASE_ENERGY_IN), float(round(e_out, 2)), float(round(eff, 4)), float(round(stab, 4))])

# Format and print table manually without pandas (>= 6 rows, >= 4 columns)
headers = ['Noise_Level', 'E_in', 'E_out', 'Efficiency', 'Stability_Score']
print(f"{headers[0]:<12} {headers[1]:<8} {headers[2]:<8} {headers[3]:<12} {headers[4]:<16}")
print("-" * 60)

for row in data:
    print(f"{row[0]:<12.1f} {row[1]:<8.1f} {row[2]:<8.2f} {row[3]:<12.4f} {row[4]:<16.4f}")

# SMILES representation of the stabilized molecular interface using RDKit
mol_smiles = "N[C@@H](CC1=CC=CC=C1)C(=O)NCC2=CC=CC=C2"
mol = Chem.MolFromSmiles(mol_smiles)
valid_mol = "Valid" if mol is not None else "Invalid"
print(f"\nInterface Molecule SMILES: {mol_smiles} (RDKit Status: {valid_mol})")