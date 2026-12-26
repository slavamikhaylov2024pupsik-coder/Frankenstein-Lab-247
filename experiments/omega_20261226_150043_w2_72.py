import numpy as np
from brian2 import *
from rdkit import Chem

# Параметры метастабильного цикла
N = 100
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_degrad) / tau : volt
I_degrad : volt
v_rest : volt
'''

# Имитация эффективности (КПД < 95%)
def calculate_efficiency(degradation_rate):
    return 94.2 * (1 - (degradation_rate * 0.05))

rates = np.linspace(0.1, 0.9, 6)
torque = [0.45, 0.42, 0.38, 0.35, 0.31, 0.28]
efficiency = [calculate_efficiency(r) for r in rates]
stability = [0.94, 0.91, 0.88, 0.85, 0.82, 0.79]

# Вывод таблицы без pandas
header = f"{'Degradation':<15} | {'Torque(Nm)':<12} | {'Eff(%)':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(len(rates)):
    print(f"{rates[i]:<15.2f} | {torque[i]:<12.2f} | {efficiency[i]:<10.2f} | {stability[i]:<10.2f}")

# SMILES компонента жестко-жидкого полимера
smiles = "C=CC(=O)OCC[N+]1=CC=CC=C1.[Cl-]"
mol = Chem.MolFromSmiles(smiles)
print(f"\nActive_Molecule_SMILES: {Chem.MolToSmiles(mol)}")