import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Молекулярный анализ субстрата (на основе D3: экстремофилы)
# Сульфоцистеин как компонент солевых мостиков
smiles_substrate = "CS(=O)(=O)CC(C(=O)O)N" 
mol = Chem.MolFromSmiles(smiles_substrate)
mol_weight = Descriptors.MolWt(mol)

# 2. Физические константы и параметры энергобаланса
E_degradation_per_bond = 50e-21 * joule # Энергия распада одной связи
Efficiency_limit = 0.92 # КПД преобразования деградации в ток

def simulate_entropy_neuron(degradation_rate_param):
    start_scope()
    
    # Параметры нейрона
    tau = 10*ms
    v_rest = -70*mV
    v_threshold = -50*mV
    v_reset = -80*mV
    
    # Модель: изменение потенциала зависит от скорости деградации субстрата
    # dv/dt = (v_rest - v) / tau + degradation_contribution
    eqs = '''
    dv/dt = (v_rest - v)/tau + (degradation_drive * (1/ms)) : volt (unless refractory)
    degradation_drive : volt
    '''
    
    G = NeuronGroup(1, eqs, threshold='v > v_threshold', reset='v = v_reset', refractory=5*ms, method='exact')
    G.v = v_rest
    G.degradation_drive = degradation_rate_param * mV
    
    M = SpikeMonitor(G)
    run(100*ms)
    
    # Расчет энергопотребления
    num_spikes = M.num_spikes
    energy_out = num_spikes * 1e-12 * joule # Условная энергия одного спайка (1 pJ)
    energy_in = (num_spikes / Efficiency_limit) * E_degradation_per_bond * 1e9 # Масштабировано
    
    return num_spikes, energy_in, energy_out

# 3. Численный скан (Sweep) параметров
print(f"{'Degradation Rate (mV/ms)':<25} | {'Spikes':<10} | {'E_in (nJ)':<15} | {'E_out (pJ)':<15} | {'Efficiency'}")
print("-" * 85)

rates = np.linspace(1.0, 5.0, 7)
for r in rates:
    spikes, e_in, e_out = simulate_entropy_neuron(r)
    eff = (e_out / (e_in * 1000)) if e_in > 0 else 0 # Приведение порядков для проверки
    print(f"{r:<25.2f} | {spikes:<10} | {e_in/1e-9:<15.4f} | {e_out/1e-12:<15.2f} | {eff:.4f}")

# Проверка закона сохранения энергии
# E_out должна быть меньше E_in (с учетом потерь в системе регенерации)
# В данной модели e_in - это химический потенциал, e_out - электрический выход.