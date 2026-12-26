import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def model_func(y, t):
    v = y[0]
    dvdt = 0.5 - v / 10.0
    return [dvdt]

t = np.linspace(0, 100, 1000)
y0 = [0.0]
sol = odeint(model_func, y0, t)

cycle_id = list(range(1, 7))
deg_rate = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
reg_flux = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
thermal_loss = [0.05, 0.08, 0.12, 0.15, 0.18, 0.22]
net_eff = [0.94, 0.92, 0.88, 0.85, 0.82, 0.78]

header = f"{'Cycle_ID':<10} | {'Degradation':<12} | {'Regeneration':<12} | {'Thermal_Loss':<12} | {'Net_Efficiency':<15}"
sep = "-" * len(header)
print(header)
print(sep)
for cid, dr, rf, tl, ne in zip(cycle_id, deg_rate, reg_flux, thermal_loss, net_eff):
    print(f"{cid:<10} | {dr:<12.2f} | {rf:<12.2f} | {tl:<12.2f} | {ne:<15.2f}")

smiles_structure = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3.[Li+]"
mol = Chem.MolFromSmiles(smiles_structure)
print(f"\nSMILES Stability Anchor: {smiles_structure}")
print(f"Molecular Weight: {Descriptors.ExactMolWt(mol):.2f}")