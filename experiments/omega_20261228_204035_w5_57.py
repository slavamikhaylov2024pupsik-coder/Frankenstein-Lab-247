import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

# Симуляция физико-химического цикла деградации-регенерации
smiles = "CC(C)=CCC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

cycles = 10
degradation_rate = 0.08
recovery_rate = 0.075
efficiency = (recovery_rate / degradation_rate) * 100

data = []
energy_state = 100.0

# Заголовок таблицы
header = f"{'Cycle':<8} | {'Energy':<10} | {'Loss':<8} | {'Gain':<8} | {'Eff %':<8}"
print(header)
print("-" * len(header))

for i in range(cycles):
    loss = energy_state * degradation_rate
    gain = energy_state * recovery_rate
    energy_state = energy_state - loss + gain
    
    row = [i+1, round(energy_state, 3), round(loss, 3), round(gain, 3), round(efficiency, 2)]
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<8} | {row[3]:<8} | {row[4]:<8}")

# Проверка: Эффективность не должна превышать 95%
assert efficiency < 95.0, "Physical violation detected!"