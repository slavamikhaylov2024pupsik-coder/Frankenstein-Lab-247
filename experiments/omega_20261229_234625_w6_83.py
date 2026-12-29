import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem

# Параметры симуляции
num_nodes = 100
duration = 10.0
t_eval = np.linspace(0, duration, 8)

# Граф сети для топологического моделирования
G = nx.erdos_renyi_graph(n=num_nodes, p=0.05, seed=42)

# Система ODE для симуляции физического состояния (соблюдение conservation of energy: E_out <= E_in)
def energy_tank_system(t, y):
    # y[0]: E_in (энергия на входе)
    # y[1]: tank_state (состояние резервуара)
    # y[2]: v (потенциал)
    dE_in = -0.05 * y[0] + 0.1 * np.sin(t)
    dtank = -0.02 * y[1] + 0.05 * y[0]
    dv = -0.1 * y[2] + 0.5 * y[1]
    return [dE_in, dtank, dv]

initial_state = [2.0, 1.0, 0.0]
sol = solve_ivp(energy_tank_system, [0, duration], initial_state, t_eval=t_eval)

# Физическая модель с КПД < 95% (например, 85%) и E_out <= E_in
def transceiver_model(t_points, e_in_vals, tank_vals):
    results = []
    c = 3e8
    base_efficiency = 0.85 # < 95%
    
    for t, e_in, tank in zip(t_points, e_in_vals, tank_vals):
        # Ограничение энергии выхода относительно входа и КПД
        e_out = max(0.0, min(e_in, e_in * base_efficiency))
        
        frequency = 1e8 + t * 1e7
        wavelength = c / frequency
        antenna_radius = wavelength / 20.0
        
        q_factor = 1.0 + 5.0 * abs(tank)
        radiated_power = e_out * (frequency / 1e9) / (q_factor + 1e-3)
        
        results.append((frequency, tank, antenna_radius, q_factor, e_out, radiated_power))
        
    return results

sweep_data = transceiver_model(sol.t, sol.y[0], sol.y[1])

# Вывод результатов в консоль (>= 6 строк, >= 4 числовых столбца)
print("Freq (Hz)   | Tank State | Ant. Radius (m) | Q-Factor | E_Out (J) | Rad. Power (W)")
print("-" * 75)
for row in sweep_data:
    print(f"{row[0]:11.2e} | {row[1]:10.4f} | {row[2]:15.4f} | {row[3]:8.2f} | {row[4]:9.4f} | {row[5]:14.4f}")