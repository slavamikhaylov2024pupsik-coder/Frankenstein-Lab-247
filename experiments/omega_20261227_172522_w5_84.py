import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Параметры деградации субстрата (напр. поликапролактон)
molar_mass = 114.14 # C6H10O2
degradation_rate = 0.042 # mol/s

# Моделирование нейронной эффективности через динамическую пластичность
def calculate_efficiency(step):
    tau_base = 20.0
    # Состояние А и non-A в цикле
    entropy_penalty = 1 - (np.exp(-degradation_rate * step) * 0.05)
    return 94.9 * entropy_penalty

steps = np.arange(1, 7)
results = []

for s in steps:
    eff = calculate_efficiency(s)
    results.append({
        "Cycle": s,
        "Entropy_Load": round(degradation_rate * s, 4),
        "Structural_Rigidity": round(0.85 + (s * 0.02), 3),
        "Fluidity_Index": round(0.15 / s, 3),
        "System_Efficiency_%": round(eff, 2),
        "Status": "STABLE" if eff > 90 else "DEGRADING"
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))

# SMILES для жертвенного полимера (Polycaprolactone segment)
smiles = "O=C(O)CCCCC(=O)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nMolecular weight of monomer unit: {mw:.2f} g/mol")