import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

# Define Molecule: Hyoscyamine
smiles = "CN1[C@H]2CC[C@@H]1[C@H](C[C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)C"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# Simulation of Transduction Efficiency
def simulate_transduction(metamaterial_factor):
    # Efficiency constrained to < 95%
    base_eff = 0.94
    return base_eff * (1 - abs(0.5 - metamaterial_factor))

factors = np.linspace(0.1, 0.9, 6)
results = []

for f in factors:
    eff = simulate_transduction(f)
    results.append({
        "Meta_Factor": round(f, 2),
        "Alkaloid_MW": round(mw, 2),
        "Spike_Rate_Hz": round(15.5 * f, 2),
        "Transduction_Eff": round(eff, 4),
        "Cognitive_J_Space": round(eff * 100, 2),
        "Quantum_Noise": round(1 - eff, 4)
    })

df = pd.DataFrame(results)
print(df.to_string(index=False))