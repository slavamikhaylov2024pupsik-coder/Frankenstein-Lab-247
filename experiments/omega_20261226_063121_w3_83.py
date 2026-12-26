import numpy as np
from rdkit import Chem

# Define the biomimetic polymer unit
polymer_smiles = "C1(F)(F)C(F)(F)C(C(=O)O)C(F)(F)C1" 

def simulate_filtration_efficiency(contaminant_mass, surface_area):
    # Efficiency < 95% due to entropy-driven degradation
    base_rate = 0.94
    entropy_penalty = 0.0002 * (contaminant_mass / surface_area)
    return max(0.80, base_rate - entropy_penalty)

contaminant_loads = [10, 50, 100, 250, 500, 1000]
efficiency_data = [simulate_filtration_efficiency(c, 5.0) for c in contaminant_loads]
spike_voltages = [35.2, 38.5, 41.2, 45.8, 49.3, 52.1]
recovery_rates = [1.2, 1.5, 1.9, 2.4, 3.1, 4.0]
confidence_scores = [0.94, 0.92, 0.90, 0.88, 0.86, 0.84]

# Print table using formatted strings instead of pandas
header = f"{'Load(mg/L)':<15} | {'Eff(%)':<10} | {'Voltage(mV)':<12} | {'Recovery(s)':<12} | {'Conf':<6}"
print(header)
print("-" * len(header))

for i in range(len(contaminant_loads)):
    print(f"{contaminant_loads[i]:<15} | {round(efficiency_data[i]*100, 2):<10} | {spike_voltages[i]:<12} | {recovery_rates[i]:<12} | {confidence_scores[i]:<6}")

# Validation check for chemical structure
mol = Chem.MolFromSmiles(polymer_smiles)
if mol:
    print(f"\nStructure validated: {Chem.MolToMolBlock(mol)[:50]}...")