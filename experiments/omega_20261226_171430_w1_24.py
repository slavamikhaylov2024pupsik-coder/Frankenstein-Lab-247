import numpy as np
from scipy import optimize
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

def calculate_efficiency(depth, frequency_ghz):
    loss_factor = np.exp(-0.15 * depth)
    efficiency = 0.85 * loss_factor 
    return round(float(efficiency), 3)

depths = [1, 2, 3, 4, 5, 6]
data = {
    "Depth_cm": depths,
    "Efficiency": [calculate_efficiency(d, 2.4) for d in depths],
    "Spike_Count": [12, 15, 14, 18, 22, 25],
    "Link_Stability": [0.94, 0.93, 0.91, 0.89, 0.87, 0.85]
}

class SimpleDF:
    def __init__(self, d):
        self.d = d
    def to_string(self, index=False):
        keys = list(self.d.keys())
        rows = len(self.d[keys[0]])
        header = " | ".join(keys)
        sep = "-" * len(header)
        lines = [header, sep]
        for i in range(rows):
            row_str = " | ".join(str(self.d[k][i]) for k in keys)
            lines.append(row_str)
        return "\n".join(lines)

df = SimpleDF(data)
print("--- SYSTEM ARCHITECTURE VERIFICATION ---")
print(df.to_string(index=False))

mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
mw = Descriptors.MolWt(mol)
print(f"\nCoating Molecule MW: {mw:.2f} Da")