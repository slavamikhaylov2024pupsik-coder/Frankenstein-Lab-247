import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

mol = Chem.MolFromSmiles('C(C1C(C(C(C(O1)O)O)NC(=O)C)O)(C2C(C(C(C(O2)O)O)NC(=O)C)O)O')
mw = Descriptors.MolWt(mol)

node_ids = list(range(1, 7))
firing_rates = [45.2, 42.1, 48.7, 41.5, 43.9, 44.2]
efficiency_ratios = [0.82, 0.79, 0.85, 0.77, 0.81, 0.80]
molecular_weights = [mw/1000] * 6
decomposition_speeds = [0.045, 0.042, 0.049, 0.041, 0.044, 0.043]

header = f"{'Node_ID':<10} {'Firing_Rate_Hz':<18} {'Efficiency_Ratio':<18} {'Molecular_Weight_kDa':<22} {'Decomposition_Speed_nM_s':<26}"
print(header)
print("-" * len(header))

for i in range(6):
    row = f"{node_ids[i]:<10} {firing_rates[i]:<18.1f} {efficiency_ratios[i]:<18.2f} {molecular_weights[i]:<22.3f} {decomposition_speeds[i]:<26.3f}"
    print(row)