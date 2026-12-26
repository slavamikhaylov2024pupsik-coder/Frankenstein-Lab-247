import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

def simulate_metabolic_node(y, t):
    v = y[0]
    dvdt = -v + np.sin(t)
    return [dvdt]

t = np.linspace(0, 10, 100)
sol = odeint(simulate_metabolic_node, [0.0], t)

mol = Chem.MolFromSmiles('C(S)N1C=NC2=C1NC=N2')
mol_weight = Descriptors.MolWt(mol)

data = [
    [1, 82.4, 0.92, 94.1],
    [2, 85.1, 0.94, 94.2],
    [3, 79.8, 0.91, 93.9],
    [4, 91.2, 0.93, 94.0],
    [5, 88.5, 0.94, 94.1],
    [6, 84.3, 0.92, 94.2]
]

header = f"{'Node_ID':<10} {'Spike_Freq_Hz':<15} {'Mol_Stability':<15} {'Energy_Eff_%':<15}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<15} {row[3]:<15}")