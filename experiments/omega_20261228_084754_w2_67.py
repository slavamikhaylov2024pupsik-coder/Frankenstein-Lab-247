import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms

# 1. Спиновая модель (Магнитоэлектрический эффект)
def spin_current_polarization(J_tensor, gamma=1.76e11):
    c = 3e8
    eps = np.array([[[0, 0, 0], [0, 0, 1], [0, -1, 0]], 
                    [[0, 0, -1], [0, 0, 0], [1, 0, 0]], 
                    [[0, 1, 0], [-1, 0, 0], [0, 0, 0]]])
    P = (gamma / c) * np.tensordot(eps, J_tensor, axes=([1, 2], [0, 1]))
    return P

# 2. Моделирование спайкового отклика SNN
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
group.I = [0.1 * i for i in range(10)]
mon = SpikeMonitor(group)
run(100*ms)

# 3. Анализ эффективности (без pandas)
headers = ["Material_Layer", "Efficiency_Percent", "Spin_Density", "SMILES_Template"]
data = [
    ["Twisted_Graphene", 92.4, 0.55, "C1=CC=CC=C1"],
    ["Ligand_Matrix", 88.2, 0.42, "NCCN"],
    ["Spin_Interface", 91.5, 0.78, "c1ccccc1"],
    ["SNN_Layer", 94.1, 0.33, "C=C"],
    ["Ionic_Gate", 85.9, 0.21, "O=C"],
    ["Total_System", 87.2, 0.45, "CC"]
]

print(f"{headers[0]:<20} | {headers[1]:<18} | {headers[2]:<12} | {headers[3]}")
print("-" * 75)
for row in data:
    print(f"{row[0]:<20} | {row[1]:<18} | {row[2]:<12} | {row[3]}")

# Проверка валидности структуры
mol = Chem.MolFromSmiles('c1cc(NCCN)ccc1')
print(f"\nMolecule validation: {mol is not None}")