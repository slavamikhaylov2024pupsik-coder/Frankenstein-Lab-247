import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope

# Параметры саморегулирующейся системы
cycles = 10
decay_rate = 0.08
recovery_rate = 0.075
efficiency = 1 - (decay_rate - recovery_rate)

# Генерация данных
header = ["Cycle", "Integrity", "Ion_Flux", "Efficiency"]
data = []
for i in range(cycles):
    structural_integrity = 1.0 - (i * (decay_rate - recovery_rate))
    ion_flux = np.random.normal(0.5, 0.1)
    data.append([i, round(structural_integrity, 4), round(ion_flux, 4), round(efficiency * 100, 2)])

print(f"{header[0]:<8} | {header[1]:<12} | {header[2]:<10} | {header[3]:<10}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<10} | {row[3]:<10}")

# Молекулярная сигнатура
smiles_structure = "O([Si](O)(O)O)[Si](O)(O)O.[Na+]"
mol = Chem.MolFromSmiles(smiles_structure)
print(f"\nSystem Molecular Signature (SMILES): {Chem.MolToSmiles(mol)}")

# Нейронная сеть
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v - 10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV')
group.v = 0*mV
group.I = 'np.random.rand() * 5*mV'
print(f"\nNeural architecture initialized: {len(group)} nodes active for structural monitoring.")