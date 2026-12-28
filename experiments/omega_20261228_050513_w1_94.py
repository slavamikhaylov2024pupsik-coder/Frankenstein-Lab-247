import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

smiles_str = "CC1=C(C(=C(S1)C)C#N)S"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

def compute_meta_properties(eta_vals):
    results = []
    for eta in eta_vals:
        if eta < 0.5:
            g = 0.0
            stiff = 0.0
        else:
            g = (2 * eta + 1) * np.sqrt(4 * eta**2 - 1) / (3 * np.sqrt(3) * eta**2)
            stiff = 120.5 * g
        deg_power = 15.0 * np.exp(-eta)
        efficiency = max(0.0, min(92.5, 70.0 + 15.0 * g))
        results.append({
            "Strain_eta": eta,
            "Topological_g": round(g, 4),
            "Stiffness_MPa": round(stiff, 2),
            "Degradation_Power_mW": round(deg_power, 2),
            "Efficiency_pct": round(efficiency, 2)
        })
    return pd.DataFrame(results)

etas = np.array([0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0])
df_physics = compute_meta_properties(etas)

print("=== PARACONSISTENT FUSION R&D REPORT TABLE ===")
summary_table = pd.DataFrame({
    "State_ID": [f"S_{i}" for i in range(len(etas))],
    "Strain_eta": etas,
    "Topological_g": df_physics["Topological_g"],
    "Stiffness_MPa": df_physics["Stiffness_MPa"],
    "Degradation_Power_mW": df_physics["Degradation_Power_mW"],
    "Efficiency_pct": df_physics["Efficiency_pct"]
})
print(summary_table.to_string(index=False))
print(f"\nRDKit Molecule MW: {mw:.2f}, LogP: {logp:.2f}")
print("Simulation completed successfully.")