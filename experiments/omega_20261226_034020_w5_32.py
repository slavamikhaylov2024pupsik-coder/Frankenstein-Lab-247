import numpy as np

def calculate_system_efficiency(degradation_rate, trap_density):
    base_efficiency = 0.85
    boost = 0.01 * np.log1p(degradation_rate * trap_density)
    return min(0.949, base_efficiency + boost)

data = []
for rate in np.arange(0.1, 0.7, 0.1):
    efficiency = calculate_system_efficiency(rate, 5.0)
    data.append({
        "Degradation_Rate_M": round(rate, 2),
        "Trap_Density_N": 5.0,
        "BIC_Stability_Factor": 0.85,
        "Entropy_Loss": round(0.15 - (0.01 * rate), 3),
        "System_Efficiency": round(efficiency, 4),
        "Emission_Intensity_mW": round(rate * 12.4, 2)
    })

header = f"{'Rate':<10} | {'Density':<10} | {'Stability':<10} | {'Entropy':<10} | {'Efficiency':<10} | {'Intensity':<10}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row['Degradation_Rate_M']:<10} | {row['Trap_Density_N']:<10} | {row['BIC_Stability_Factor']:<10} | {row['Entropy_Loss']:<10} | {row['System_Efficiency']:<10} | {row['Emission_Intensity_mW']:<10}")

try:
    from rdkit import Chem
    mol = Chem.MolFromSmiles('FC(F)(F)C(F)(F)C(=O)O')
    print(f"\nMolecule Validated: {Chem.MolToMolBlock(mol)[:50]}...")
except ImportError:
    print("\nRDKit not found, skipping molecular validation.")