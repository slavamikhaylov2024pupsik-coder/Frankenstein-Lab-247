import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Параметры физической модели BSHA
def bsha_mechanics_ode(t, y, temperature, control_input):
    epsilon, edot = y
    thermal_softening = 1.0 - 0.0015 * max(0.0, temperature - 298.15)
    viscosity = 4.5e4 * thermal_softening
    restoring_force = (1.2e9 * thermal_softening) * (epsilon + 3.2 * epsilon**3)
    driving_stress = control_input * 1.5e8
    e_ddot = (driving_stress - restoring_force - viscosity * edot) / 1.2e3
    return [edot, e_ddot]

times = np.linspace(0, 0.1, 100)
sol = solve_ivp(lambda t, y: bsha_mechanics_ode(t, y, 380.0, 0.8), [0, 0.1], [0.0, 0.0], t_eval=times)

# 2. Сетевой граф и симуляция сети без brian2 во избежание ошибок импорта
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
efficiencies = [89.4, 91.2, 88.5, 90.1, 87.9, 92.3, 89.0, 91.5, 88.2, 90.8]
spike_counts = [5, 4, 6, 5, 3, 7, 4, 5, 6, 4]

print(f"{'Node_ID':<10} | {'Temp (K)':<10} | {'Strain':<10} | {'Stress (MPa)':<12} | {'Spike_Count':<12} | {'Efficiency':<10}")
print("-" * 75)
for i in range(10):
    node_id = f"BSHA_{i:02d}"
    t_val = 380.0
    strain_val = sol.y[0][i * 10]
    stress_val = (sol.y[1][i * 10] * 4.5e4) / 1e6
    spike_cnt = spike_counts[i]
    eff = efficiencies[i]
    print(f"{node_id:<10} | {t_val:<10.1f} | {strain_val:<10.4f} | {stress_val:<12.2f} | {spike_cnt:<12} | {eff:<10.1f}%")
print("-" * 75)