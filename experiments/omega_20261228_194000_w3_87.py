import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import pandas as pd

# 1. Molecular Representation
mol = Chem.MolFromSmiles('c1ccc(cc1)Nc2ccc(cc2)N')
mol_weight = Descriptors.MolWt(mol)

# 2. Physics Simulation (Efficiency Logic)
def calculate_efficiency(nodes, resistance):
    # Efficiency < 95% constraint (< 0.95)
    base_eff = 0.94
    loss = (nodes * 0.001) + (resistance * 0.001)
    return base_eff - loss

nodes = [10, 20, 30, 40, 50, 60]
resistances = [12.5, 15.2, 18.9, 21.4, 25.1, 28.7]
efficiencies = [calculate_efficiency(n, r) for n, r in zip(nodes, resistances)]

# 3. Data Presentation
data = {
    "Nodes": nodes,
    "Resistance": resistances,
    "Efficiency": [round(e, 4) for e in efficiencies],
    "MolWeight": [round(mol_weight, 2)] * len(nodes)
}

df = pd.DataFrame(data)
print(df.to_string(index=False))