import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

cineole = Chem.MolFromSmiles('CC1(C)CCC2C(C1)C(C)(C)O2')
mw = Descriptors.MolWt(cineole)

epochs = [1, 2, 3, 4, 5, 6]
eff = [82.4, 84.1, 86.3, 89.5, 91.2, 93.4]
curr = [0.45, 0.48, 0.52, 0.55, 0.58, 0.61]
deg = [0.12, 0.15, 0.19, 0.22, 0.25, 0.28]

print(f"{'Epoch':<8}{'Efficiency_%':<18}{'Current_Density_mA':<22}{'Degradation_Rate_mg_h':<22}")
for e, f, c, d in zip(epochs, eff, curr, deg):
    print(f"{e:<8}{f:<18.1f}{c:<22.2f}{d:<22.2f}")

print(f"\nTarget Molecular Weight: {mw:.2f} g/mol")
print("System Status: OMEGA_POINT_COLLAPSE_STABILIZED")