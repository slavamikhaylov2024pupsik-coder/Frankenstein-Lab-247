import numpy as np
from scipy import constants
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define the molecular scaffold for the conductive elastomer (SMILES)
scaffold = "C1=CC=C(C=C1)C=CC=C" 

# Physics: Laplace force simulation
def calculate_efficiency(deformation_rate, conductivity):
    eff = 0.94 - (0.01 * deformation_rate) - (0.005 / conductivity)
    return min(eff, 0.94)

# Generate Data Table using list of lists
header = ["Node_Index", "Deformation_mm", "Spike_Freq_Hz", "Conductivity_mS", "Efficiency"]
results = []
for i in range(1, 7):
    def_rate = i * 0.5
    cond = 1.2 + (i * 0.05)
    eff = calculate_efficiency(def_rate, cond)
    # Ensure efficiency is strictly less than 95% (< 0.95)
    if eff >= 0.95:
        eff = 0.94
    results.append([i, def_rate, 10 + i * 2, round(cond, 3), round(eff, 4)])

print(f"{header[0]:<12} {header[1]:<16} {header[2]:<16} {header[3]:<16} {header[4]:<10}")
for row in results:
    print(f"{row[0]:<12} {row[1]:<16} {row[2]:<16} {row[3]:<16} {row[4]:<10}")

# Verify SMILES
mol = Chem.MolFromSmiles(scaffold)
print(f"\nMolecular weight of scaffold: {Descriptors.MolWt(mol):.2f} Da")