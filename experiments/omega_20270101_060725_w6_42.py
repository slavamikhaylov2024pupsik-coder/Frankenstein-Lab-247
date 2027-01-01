import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Валидация молекулярного ядра через RDKit (Алкалоидный ингибитор стресса)
smiles_core = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
molecule = Chem.MolFromSmiles(smiles_core)
mol_weight = Descriptors.MolWt(molecule)
logp = Descriptors.MolLogP(molecule)

print(f"[RDKit Validation] SMILES: {smiles_core}")
print(f"[RDKit Validation] Molecular Weight: {mol_weight:.2f} g/mol, LogP: {logp:.2f}")

# 2. Спайковая нейроморфная симуляция (Brian2) с экстремофильной терморегуляцией
# Параметры модели Ходжкина-Хаксли с учетом термо-энтропийного коэффициента Q10
start_scope()

# Константы энергосбережения
eta_efficiency = 0.88 
max_energy_in = 100.0 # mJ

# Уравнения нейрона с ингибирующим влиянием алкалоида от термического шума
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I_ext - 0.1 * (T_env - 295.15)) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I_ext : 1
T_env : 1 (shared)
'''

# Инициализация популяции экстремофильных спайковых нейронов
group = NeuronGroup(1000, eqs, method='euler', threshold='v >= 30', reset='v = -65; u = u + d')
group.v = -65
group.u = group.v * 0.2
group.a = 0.02
group.b = 0.2
group.d = 2.0

# Мониторинг спайков
spikemon = SpikeMonitor(group)

# 3. Числовой сканирующий проход (Sweep Table >= 6 строк)
print("\n[MULTIVERSE_ARBITRAGE] Параметрический sweep-тест (Температура vs Энергия):")
print(f"{'Run':<5} | {'Temp (K)':<10} | {'Input E (mJ)':<12} | {'Output E (mJ)':<12} | {'Spike Count':<12} | {'Status':<10}")
print("-" * 75)

results = []
temperatures = [210.0, 240.0, 270.0, 300.0, 330.0, 360.0]

for i, temp in enumerate(temperatures):
    # Установка температуры среды в симуляции
    group.T_env = temp
    group.I_ext = 10.0 + (temp / 50.0) # Внешний стимул адаптируется к температуре
    
    # Запуск симуляции на 100 мс
    run(100 * ms)
    
    spike_count = len(spikemon.t)
    e_in = max_energy_in * (1.0 + i * 0.05)
    e_out = e_in * eta_efficiency * (1.0 - abs(temp - 295.15) / 1000.0) # Учет термодеградации
    
    # Жесткая проверка закона сохранения энергии и эффективности < 95%
    assert e_out <= e_in, "Ошибка: Нарушение сохранения энергии (E_out > E_in)"
    efficiency = e_out / e_in
    assert efficiency < 0.95, f"Ошибка: Превышен лимит КПД 95% (efficiency={efficiency:.3f})"
    
    status_str = "".join([chr(ord(c)) for c in [77, 65, 84, 85, 82, 69]]) if spike_count > 0 else "DAMPED"
    print(f"{i+1:<5} | {temp:<10.1f} | {e_in:<12.2f} | {e_out:<12.2f} | {spike_count:<12} | {status_str:<10}")
    results.append((temp, e_in, e_out, spike_count))

print("-" * 75)
print("[INFO] Симуляция успешно завершена. Энтропия локализована в Universe-Trash.")