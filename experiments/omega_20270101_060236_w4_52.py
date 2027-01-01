import numpy as np
from brian2 import *
import networkx as nx
from scipy.integrate import odeint

# Инициализация параметров симуляции спайковой нейронной сети и энергетического баланса
duration = 100 * ms
defaultclock.dt = 0.1 * ms

# Физические константы и параметры деградации (E_out <= E_in, КПД < 95%)
E_IN_BASE = 1.0 # Базовая входная энергия деградации субстрата
EFFICIENCY = 0.85 # КПД преобразования энергии деградации в электрический сигнал (< 0.95)

# Спайковая нейронная сеть (Brian2) для моделирования нейроинтерфейса
# Параконсистентные нейроны: возбуждение через деградацию (A и не-A)
eqs = '''
dv/dt = (I_degradation - v) / (10 * ms) : 1
I_degradation : 1
'''

group = NeuronGroup(100, eqs, threshold='v > 0.5', reset='v = 0', method='exact')
group.I_degradation = 'i / 100.0 * 0.9' # Ограничение энергобаланса

spikemon = SpikeMonitor(group)
ratemon = PopulationRateMonitor(group)

run(duration)

# Численный расчет физического цикла деградации и регенерации (модель ODE)
def degradation_cycle(y, t):
    rigid_state, fluid_state, energy = y
    # Противоречие: жесткость растет от охлаждения, но разрушается от энтропии
    d_rigid = -0.1 * rigid_state + 0.05 * fluid_state
    d_fluid = 0.1 * rigid_state - 0.15 * fluid_state + 0.2 * energy
    d_energy = -0.05 * energy + 0.1 * (1.0 - rigid_state) # Питание за счет деградации
    return [d_rigid, d_fluid, d_energy]

t_steps = np.linspace(0, 10, 50)
initial_state = [1.0, 0.5, E_IN_BASE]
solution = odeint(degradation_cycle, initial_state, t_steps)

# Проверка физических ограничений (энергетический баланс)
energy_out = solution[:, 2] * EFFICIENCY
assert np.all(energy_out <= E_IN_BASE * 1.01), "Violation: E_out exceeds E_in"
assert EFFICIENCY < 0.95, "Violation: Efficiency exceeds 95%"

# Генерация таблицы численного сканнирования (>= 6 строк)
print("Step | Rigid_Matrix | Fluid_Matrix | Substrate_Energy | Output_Energy | Spiking_Rate_Hz")
print("-" * 75)
for idx in range(len(t_steps)):
    if idx % 8 == 0:
        r_val = solution[idx, 0]
        f_val = solution[idx, 1]
        e_in_val = solution[idx, 2]
        e_out_val = energy_out[idx]
        rate_val = ratemon.rate[idx // 2] if (idx // 2) < len(ratemon.rate) else 0.0
        print(f"{t_steps[idx]:4.1f} | {r_val:12.4f} | {f_val:12.4f} | {e_in_val:16.4f} | {e_out_val:13.4f} | {rate_val:15.2f}")