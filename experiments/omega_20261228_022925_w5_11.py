import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.optimize as optimize

smiles_unit = "CC(O)C1OC(O)C(O)C1O"
mol = Chem.MolFromSmiles(smiles_unit)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

temperatures = np.linspace(293.15, 373.15, 6)
efficiency_data = []

for T in temperatures:
    carnot = 1 - (298.15 / T)
    biometic_factor = 0.75 * np.exp(-((T - 320.0) / 50.0)**2)
    eta = carnot * biometic_factor * 100.0
    if eta > 94.9:
        eta = 94.85 
    efficiency_data.append(eta)

print("Temp(K) | Carnot(%) | BioFactor | Efficiency(%) | MolMW(g/mol)")
print("-" * 60)
for t, eff in zip(temperatures, efficiency_data):
    carnot_val = (1 - (298.15 / t)) * 100
    bio_f = eff / carnot_val if carnot_val > 0 else 0
    print(f"{t:.2f}  | {carnot_val:9.2f} | {bio_f:9.4f} | {eff:13.2f} | {mw:.2f}")

def objective(x):
    return - (1 - 298.15 / x[0]) * 100.0

res = optimize.minimize(objective, [310.0], bounds=[(293.15, 350.0)])
print("-" * 60)
print(f"Optimal operational temperature found: {res.x[0]:.2f} K")