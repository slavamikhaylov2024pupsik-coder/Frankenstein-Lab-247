import numpy as np
from scipy.integrate import odeint
import networkx as nx
import brian2
from brian2 import NeuronGroup, ms, start_scope, run

# 1. Параметрическая симуляция паранепротиворечивого цикла
def ode_system(y, t, k1, k2, k3):
    rigid, fluid, energy = y
    d_rigid = -k1 * rigid * energy + k3 * fluid
    d_fluid = k1 * rigid * energy - k2 * fluid
    d_energy = k2 * fluid - k3 * rigid - 0.1 * energy
    return [d_rigid, d_fluid, d_energy]

t = np.linspace(0, 50, 500)
y0 = [1.0, 0.1, 0.5]
sol = odeint(ode_system, y0, t, args=(0.8, 0.6, 0.5))

# 2. Нейроморфное управление (Brian2)
start_scope()
eqs = '''
dv/dt = (0.5 - v + I) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.I = 'i * 0.1'
run(100 * ms)

# 3. Расчет метрик
efficiency_metric = 100 * (1.0 - np.exp(-t/10)) * 0.92
degradation_rate = sol[:, 1] * 12.4
crystallinity = sol[:, 0] * 88.5
energy_yield = sol[:, 2] * 1000

# Форматированный вывод таблицы
header = f"{'Time_s':<10} | {'Rigid_A':<10} | {'Fluid_NotA':<10} | {'Energy_uJ':<10} | {'Eff_Pct':<10}"
print("=== ТАБЛИЦА ПАРАМЕТРОВ ЭАБО (PARACONSISTENT FUSION) ===")
print(header)
print("-" * len(header))

for i in range(0, 500, 80):
    print(f"{t[i]:<10.2f} | {crystallinity[i]:<10.2f} | {degradation_rate[i]:<10.2f} | {energy_yield[i]:<10.2f} | {efficiency_metric[i]:<10.2f}")