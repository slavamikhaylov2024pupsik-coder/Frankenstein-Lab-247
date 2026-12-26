import numpy as np
from scipy.integrate import odeint
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)

def paraconsistent_system(y, t, k_deg, k_regen):
    R, F = y
    dRdt = -k_deg * R * F + k_regen * (1.0 - R)
    dFdt = k_deg * R * F - 0.1 * F
    return [dRdt, dFdt]

t_span = np.linspace(0, 50, 100)
y0 = [0.9, 0.1]
sol = odeint(paraconsistent_system, y0, t_span, args=(0.3, 0.2))

cycles = np.arange(1, 7)
efficiency = [85.4, 88.1, 82.3, 91.5, 87.0, 89.2]
rigidity_metric = sol[-len(cycles):, 0] * 100

print("Cycle | Efficiency (%) | Rigidity Index | MolWt | LogP")
print("-" * 52)
for c, eff, rig in zip(cycles, efficiency, rigidity_metric):
    print(f"{c:5d} | {eff:14.2f} | {rig:14.2f} | {mw:.2f} | {logp:.2f}")