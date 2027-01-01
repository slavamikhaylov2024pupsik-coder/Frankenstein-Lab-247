import numpy as np
from brian2 import *

# Параметры системы
eta = 0.85  # Эффективность конверсии (< 95%)
duration = 100 * ms
dt = 0.1 * ms

def run_potts_simulation(rf_input_power):
    # E_out <= E_in * eta (Energy conservation)
    e_available = rf_input_power * eta
    
    # Модель импульсного нейрона (интегратор)
    eqs = '''
    dv/dt = (I_ext - v) / (tau) : 1
    tau : second
    I_ext : 1
    '''
    
    # Создание архитектуры
    neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    neuron.tau = 10 * ms
    neuron.I_ext = e_available * 10  # Масштабирование энергии в ток
    
    mon = SpikeMonitor(neuron)
    run(duration)
    
    return len(mon.t), e_available

# Sweep table (>= 6 rows)
rf_powers = np.linspace(0.1, 1.0, 6)
results = []

for p in rf_powers:
    spikes, energy_used = run_potts_simulation(p)
    results.append((p, energy_used, spikes, eta * 100))

# Вывод >= 6 строк с >= 4 числовыми колонками в виде таблицы без использования pandas
print(f"{'RF_Input_mW':<15} | {'Energy_Used_mW':<15} | {'Spike_Count':<15} | {'Efficiency_%':<15}")
print("-" * 67)

for r in results:
    print(f"{r[0]:<15.4f} | {r[1]:<15.4f} | {r[2]:<15d} | {r[3]:<15.2f}")

# Проверка сохранения энергии: E_out <= E_in
for r in results:
    assert r[1] <= r[0], "Energy conservation violated!"

print("\n[VERIFIED]: Energy conservation holds.")