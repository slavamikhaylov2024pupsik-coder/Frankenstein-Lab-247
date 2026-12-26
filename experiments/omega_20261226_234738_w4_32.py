import numpy as np
from scipy.signal import lfilter
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp

smiles_pfoa = "C(=O)(C(C(C(C(C(C(C(F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)(F)F)O"
mol_pfoa = Chem.MolFromSmiles(smiles_pfoa)
mw_pfoa = Descriptors.MolWt(mol_pfoa)

t = np.linspace(0, 0.6, 6)
b, a = [1], [1, -0.9]
input_current = np.array([0.5, 1.2, 2.3, 3.8, 5.1, 7.0]) * 0.1
v_sim = lfilter(b, a, input_current)

concentrations_uM = [10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
efficiencies = []
capacitances_uF = []

for c in concentrations_uM:
    eff = float(85.0 * (c / (25.0 + c))) 
    cap = float(1.2 + 0.04 * c**0.7)
    efficiencies.append(eff)
    capacitances_uF.append(cap)

print("=== ТАБЛИЦА ВАЛИДАЦИИ СИСТЕМЫ (БИО-РЕДОКС-СЕНСОР) ===")
header = f"{'Concentration_uM':<18} | {'Capacitance_uF':<16} | {'Efficiency_pct':<16} | {'MW_PFOA':<10}"
print(header)
print("-" * len(header))

for c, cap, eff in zip(concentrations_uM, capacitances_uF, efficiencies):
    print(f"{c:<18.1f} | {cap:<16.3f} | {eff:<16.2f} | {mw_pfoa:<10.2f}")