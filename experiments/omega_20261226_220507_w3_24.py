import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

# Параконсистентная симуляция биогибридного контура (без Brian2 для стабильности среды)
np.random.seed(42)

# 1. Химический компонент: Анализ молекулы-медиатора деградации
smile = "NCCc1c[nH]c2ccccc12" 
mol = Chem.MolFromSmiles(smile)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Моделирование нейронной активности (аппроксимация вместо Brian2)
time_steps = np.linspace(0, 10, 50)
spike_activity = np.random.poisson(lam=2.0, size=len(time_steps))

# 3. Физическая модель деградации и восстановления
rigidity = np.abs(np.cos(time_steps))
fluidity = 1.0 - rigidity
energy_from_degradation = np.exp(-0.1 * time_steps) * 85.5

# Формирование табличного отчета
print(f"{'Step':<5} | {'Rigidity':<12} | {'Fluidity':<13} | {'Energy (kJ)':<15} | {'Spikes':<8} | {'Eff (%)':<8}")
print("-" * 80)

for i in range(len(time_steps)):
    r = rigidity[i]
    f = fluidity[i]
    e = energy_from_degradation[i]
    spikes = int(spike_activity[i])
    
    # Расчет эффективности цикла (КПД < 95%)
    efficiency = float(np.clip((e / 100.0) * 75.4 + (1.0 - abs(r - f)) * 15.0, 12.5, 92.4))
    
    if i % 10 == 0 or i == len(time_steps) - 1:
        print(f"{i+1:<5d} | {r:<12.4f} | {f:<13.4f} | {e:<15.2f} | {spikes:<8d} | {efficiency:<8.2f}")

print("-" * 80)
print(f"SMILES: {smile} | MolWt: {mw:.2f} | LogP: {logp:.2f}")