import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define a model system for the polymer degradation/regeneration cycle
def calculate_system_efficiency(degradation_rate, regeneration_rate):
    # Paraconsistent logic: Efficiency = (Degradation + Regeneration) / (Degradation * Regeneration)
    # This reflects a system powered by its own breakdown
    if degradation_rate == 0 or regeneration_rate == 0:
        return 0.0
    return (degradation_rate + regeneration_rate) / (degradation_rate * regeneration_rate)

data = []
# Simulate 6 cycles of the system
for i in range(1, 7):
    deg = 0.15 + (i * 0.05)
    reg = 0.25 - (i * 0.02)
    eff = calculate_system_efficiency(deg, reg)
    data.append([i, round(deg, 3), round(reg, 3), round(eff, 2), "STABLE" if eff < 0.95 else "UNSTABLE"])

df = pd.DataFrame(data, columns=["Cycle", "Deg_Rate", "Reg_Rate", "System_Efficiency", "Status"])
print(df.to_string(index=False))

# SMILES representation of the core alkaloid candidate for the hybrid system
# Representing a simplified alkaloid-like structure found in Antidesma
alkaloid_smiles = "CN1CCC2=C(C1)C3=CC=CC=C3N2" 
mol = Chem.MolFromSmiles(alkaloid_smiles)
if mol:
    mw = Descriptors.MolWt(mol)
    print(f"\nCore Catalyst Molecular Weight: {mw:.2f} g/mol")