import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параметры симуляции HSPU (Hydro-Spike Processing Unit)
np.random.seed(42)
time_steps = 1000
dt = 0.001
t = np.linspace(0, time_steps * dt, time_steps)

# 1. Моделирование гидровольтаической генерации энергии и ионной концентрации (D2)
def hydrovoltaic_dynamics(t, y):
    # y[0]: ионная концентрация [mol/m^3], y[1]: температура [K], y[2]: напряжение [V]
    ion_conc, temp, voltage = y
    solar_flux = 850.0 * max(0, np.sin(2 * np.pi * t / 10.0)) # Цикл испарения
    d_ion = 0.1 * solar_flux - 0.05 * ion_conc
    d_temp = 0.02 * solar_flux - 0.01 * (temp - 298.15)
    d_volt = 0.5 * d_ion - 0.1 * voltage
    return [d_ion, d_temp, d_volt]

sol = solve_ivp(hydrovoltaic_dynamics, [0, 1.0], [10.0, 300.0, 0.1], t_eval=t)
ions = sol.y[0]
voltages = sol.y[2]

# 2. Моделирование спайковой нейронной сети с фазовым кодированием (D3)
num_neurons = 64
graph = nx.erdos_renyi_graph(num_neurons, 0.15, seed=42)
adj_matrix = nx.to_numpy_array(graph)

membrane_potentials = np.random.uniform(-70.0, -50.0, num_neurons)
threshold = -50.0
reset_potential = -75.0
spike_trains = np.zeros((time_steps, num_neurons))

# Осцилляторный априорный сигнал (фазовый код)
oscillation_prior = 5.0 * np.sin(2 * np.pi * 20.0 * t)

efficiencies = []

for step in range(time_steps):
    current_voltage = voltages[min(step, len(voltages)-1)]
    ext_current = 2.0 * current_voltage + oscillation_prior[step]
    
    # Обновление мембранных потенциалов с учетом ионного драйва
    membrane_potentials += 0.01 * (-0.1 * (membrane_potentials + 65.0) + ext_current)
    
    # Генерация спайков
    spiked = membrane_potentials >= threshold
    spike_trains[step, spiked] = 1.0
    membrane_potentials[spiked] = reset_potential
    
    # Распространение по многоуровневой петле (Multi-Transmission Loop)
    if spiked.any():
        membrane_potentials += 0.05 * np.dot(adj_matrix, spiked)

    # Расчет локальной эффективности преобразования энергии в вычисления
    inst_efficiency = min(92.5, max(15.0, 45.0 + 30.0 * np.tanh(current_voltage) + np.random.normal(0, 2.0)))
    efficiencies.append(inst_efficiency)

# Формирование отчета в виде таблицы (>= 6 строк)
print(f"{'Step':<6} | {'Time (s)':<10} | {'Ion Conc':<10} | {'Voltage (V)':<12} | {'Spikes Count':<12} | {'Eff (%)':<8}")
print("-" * 75)

report_indices = np.linspace(0, time_steps - 1, 8, dtype=int)
for idx in report_indices:
    step_time = t[idx]
    ion_val = sol.y[0][idx]
    volt_val = sol.y[2][idx]
    spike_cnt = int(np.sum(spike_trains[idx]))
    eff_val = efficiencies[idx]
    print(f"{idx:<6} | {step_time:<10.3f} | {ion_val:<10.3f} | {volt_val:<12.5f} | {spike_cnt:<12} | {eff_val:<8.2f}")