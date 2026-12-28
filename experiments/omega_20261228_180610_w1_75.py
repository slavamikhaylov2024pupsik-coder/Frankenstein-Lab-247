import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_coupling(distance_mm, frequency_ghz):
    k = 0.08  
    zeta = 0.94  
    efficiency = zeta * np.exp(-k * distance_mm / frequency_ghz)
    if efficiency >= 0.95:
        efficiency = 0.9499
    return round(float(efficiency), 4)

header = f"{'Depth_mm':<10} | {'Freq_GHz':<10} | {'Efficiency':<10} | {'Status':<10}"
print(header)
print("-" * len(header))

for d in range(1, 7):
    eff = calculate_coupling(d, 2.4)
    status = "Active" if eff > 0.8 else "Degraded"
    print(f"{d:<10} | {2.4:<10} | {eff:<10} | {status:<10}")

smiles = "CCOc1ccc(cc1)C=C" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
print(f"\nCoating SMILES: {smiles} (MW: {mw:.2f})")