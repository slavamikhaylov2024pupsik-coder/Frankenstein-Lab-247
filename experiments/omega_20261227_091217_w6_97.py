import numpy as np
from rdkit import Chem

# Simulation of the Elastic Response to Contaminant Binding
def calculate_elastic_efficiency(stiffness_factor, contaminant_load):
    base_k = 210.0 # GPa
    efficiency = (base_k * stiffness_factor) / (base_k + (contaminant_load * 1.5))
    return min(efficiency, 0.94) # Capped at 94%

load_levels = np.linspace(10, 100, 6)

# Print header
print(f"{'Load_mgL':<12} | {'Modulus_GPa':<12} | {'Efficiency':<12} | {'State':<10}")
print("-" * 55)

for load in load_levels:
    eff = calculate_elastic_efficiency(0.98, load)
    modulus = round(210 * 0.98, 2)
    state = "Active" if eff > 0.8 else "Degraded"
    print(f"{round(load, 2):<12} | {modulus:<12} | {round(eff, 4):<12} | {state:<10}")

# SMILES representation of the PFAS-binding ligand
ligand = Chem.MolFromSmiles('C(F)(F)(C(F)(F)S(=O)(=O)[O-])C(F)(F)C(F)(F)F')
print(f"\nLigand SMILES: {Chem.MolToSmiles(ligand)}")