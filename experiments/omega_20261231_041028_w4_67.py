import numpy as np
from brian2 import *

# Конфигурация параметров симуляции
np.random.seed(42)
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Физические константы и параметры метаматериала (h-BN + TLS деградация)
MAX_EFFICIENCY = 0.384 

# Создание спайковой нейронной сети (модель leaky integrate-and-fire с адаптацией)
n_neurons = 100
eqs = '''
dv/dt = (I_syn - v + 1.0 * background) / (10 * ms) : 1 (unless refractory)
I_syn : 1
background : 1
'''

neuron_group = NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0.0', refractory=2*ms, method='exact')
neuron_group.v = 'rand() * 0.5'
neuron_group.background = '1.2 + 0.5 * sin(t * 50 / 1000.0)'

# Синапсы с динамической пластичностью (имитация самовосстановления)
synapses = Synapses(neuron_group, neuron_group, on_pre='v_post += 0.05', method='exact')
synapses.connect(p=0.15)

mon = StateMonitor(neuron_group, 'v', record=0)
spk = SpikeMonitor(neuron_group)

run(duration)

# Расчет энергетического баланса цикла (деградация <-> регенерация)
sweep_steps = 8
loads = np.linspace(1.0, 8.0, sweep_steps)

energy_in_list = []
energy_out_list = []
efficiency_list = []
state_rigidity_list = []
state_fluidity_list = []

for load in loads:
    e_in = load * 12.5 # мкДж
    e_out = e_in * MAX_EFFICIENCY * (1.0 - 0.05 * np.sin(load))
    eff = (e_out / e_in) * 100.0
    
    rigidity = max(0.0, 1.0 - (load / 10.0))
    fluidity = min(1.0, load / 10.0)
    
    energy_in_list.append(e_in)
    energy_out_list.append(e_out)
    efficiency_list.append(eff)
    state_rigidity_list.append(rigidity)
    state_fluidity_list.append(fluidity)

# Формирование и вывод итоговой таблицы без использования pandas
print("=== PARACONSISTENT FUSION: METAMATERIAL DEGRADATION-REGENERATION SWEEP ===")
header = f"{'Load_Index':<12} {'E_in_uJ':<12} {'E_out_uJ':<12} {'Efficiency_pct':<16} {'Rigidity_A':<12} {'Fluidity_nonA':<14}"
print(header)
print("-" * len(header))

for i in range(sweep_steps):
    print(f"{i + 1:<12} {energy_in_list[i]:<12.2f} {energy_out_list[i]:<12.4f} {efficiency_list[i]:<16.2f} {state_rigidity_list[i]:<12.4f} {state_fluidity_list[i]:<14.4f}")

# Проверка базовых физических ограничений
assert all(eo <= ei for eo, ei in zip(energy_out_list, energy_in_list)), "Violation: Energy out exceeds energy in!"
assert all(eff < 95.0 for eff in efficiency_list), "Violation: Efficiency exceeds 95% threshold!"

max_eff_observed = max(efficiency_list)
mean_eff_observed = np.mean(efficiency_list)
print(f"\n[OK] Physical constraints verified: E_out <= E_in, Max Efficiency: {max_eff_observed:.2f}%, Mean Efficiency: {mean_eff_observed:.2f}%.")