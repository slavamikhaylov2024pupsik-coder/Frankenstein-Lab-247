import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# PFAS surrogate (PFOA) SMILES
pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(pfoa_smiles)
mw = Descriptors.MolWt(mol)

# Simulation of sensor efficiency (Efficiency < 95%)
def simulate_sensor_efficiency(pfas_concentration):
    base_eff = 94.5
    degradation = 15.0 * (1 - np.exp(-pfas_concentration * 0.2))
    return max(0, base_eff - degradation)

concentrations = [0.0, 1.0, 2.5, 5.0, 7.5, 10.0]

# Print table header
print(f"{'PFAS_Conc_nM':<15} | {'Efficiency_%':<15} | {'Status':<10}")
print("-" * 45)

# Print table rows
for c in concentrations:
    eff = simulate_sensor_efficiency(c)
    status = 'Active' if eff > 85 else 'Degraded'
    print(f"{c:<15.1f} | {eff:<15.2f} | {status:<10}")

# Binding energy calculation
def binding_energy(mw):
    return (mw * 0.015) / 1000

print(f"\nMolecular Weight: {mw:.2f} g/mol")
print(f"Binding Energy Proxy: {binding_energy(mw):.4f} eV")