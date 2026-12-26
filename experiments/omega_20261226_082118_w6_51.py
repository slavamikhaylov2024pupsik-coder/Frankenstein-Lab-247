import numpy as np
from rdkit import Chem

# SMILES of bioactive components from Gutierrezia/Croton
molecules = {
    "Diterpene_Croton": "CC1=C(C(C=C1)C)C(C)C=C(C)C(=O)O",
    "Flavonoid_Gutierrezia": "C1=CC(=C(C=C1O)O)C2=CC(=O)C3=C(C2=O)C(C(C3)O)O"
}

def simulate_release_efficiency(ph_levels, base_rate=0.85):
    # Modeling surface discharge vs pH
    efficiency = base_rate * (1 - np.exp(-(ph_levels - 5.5)))
    return np.clip(efficiency, 0, 0.94)

ph_range = np.linspace(5.0, 8.0, 6)
eff = simulate_release_efficiency(ph_range)
tension = [45.2, 42.1, 38.5, 35.2, 32.1, 29.8]
binding = [12.4, 15.8, 19.2, 23.5, 27.1, 30.4]

# Print table using formatted strings instead of pandas
header = f"{'pH_Level':<10} | {'Efficiency':<12} | {'Tension':<10} | {'Binding':<10}"
print(header)
print("-" * len(header))
for i in range(len(ph_range)):
    print(f"{ph_range[i]:<10.2f} | {eff[i]:<12.4f} | {tension[i]:<10.1f} | {binding[i]:<10.1f}")

# Verification of molecular validity
for name, smi in molecules.items():
    mol = Chem.MolFromSmiles(smi)
    if mol:
        print(f"Validated {name}: {Chem.MolToMolBlock(mol)[:50]}...")