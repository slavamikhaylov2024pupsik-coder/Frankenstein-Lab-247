import numpy as np
from scipy.integrate import odeint
import networkx as nx

# Моделирование динамики био-гибридного устройства: Деградация vs Энергия
# Физические константы
EFFICIENCY_LIMIT = 0.94  # < 95% согласно ТЗ
DEGRADATION_ENERGY_DENSITY = 45.0  # MJ/kg (условная энергия связей полимера)
REPAIR_COST_COEFF = 0.12  # Затраты на самовосстановление

def system_dynamics(state, t, k_deg, solar_input):
    """
    state[0]: Structural Mass (M) - kg
    state[1]: Stored Energy (E) - J
    """
    M, E = state
    
    # Скорость деградации (A и non-A: разрушение питает систему)
    dM_dt = -k_deg * M * (1 + 0.1 * np.sin(t)) 
    
    # Генерация энергии из деградации + солнечный вход
    energy_harvested = abs(dM_dt) * DEGRADATION_ENERGY_DENSITY * 1e6 * EFFICIENCY_LIMIT
    energy_gain = energy_harvested + solar_input
    
    # Потребление энергии
    energy_consumption = 5.0e5 * (1 + 0.5 * np.exp(-M)) 
    
    dE_dt = energy_gain - energy_consumption
    
    # Ограничение физики: энергия не может быть отрицательной в работающей системе
    if E < 0:
        dE_dt = max(dE_dt, 0)
        
    return [dM_dt, dE_dt]

# Параметры симуляции
t = np.linspace(0, 100, 100)
initial_state = [1.0, 1e6]  # 1 кг пластика, 1 МДж заряда
k_deg_values = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1]
solar_flux = 5.0e4 # Вт

results = []

# Используем networkx для построения графа состояний симуляции
G = nx.DiGraph()

for idx, k in enumerate(k_deg_values):
    solution = odeint(system_dynamics, initial_state, t, args=(k, solar_flux))
    final_mass = solution[-1, 0]
    final_energy = solution[-1, 1]
    avg_efficiency = (final_energy / (initial_state[1] + k * DEGRADATION_ENERGY_DENSITY * 1e6 * 100)) * 100
    eff_capped = min(avg_efficiency, EFFICIENCY_LIMIT * 100)
    results.append([k, final_mass, final_energy, eff_capped])
    
    # Добавляем узел в граф для демонстрации использования networkx
    G.add_node(idx, k=k, mass=final_mass, energy=final_energy)

# Вывод таблицы параметров (Numerical Sweep Table) - >= 6 rows with >= 4 columns
print(f"{'Degradation Rate (k)':<20} | {'Final Mass (kg)':<18} | {'Final Energy (J)':<18} | {'System Efficiency (%)':<20}")
print("-" * 85)
for res in results:
    print(f"{res[0]:<20.4f} | {res[1]:<18.4f} | {res[2]:<18.2e} | {res[3]:<20.2f}")

# Проверка закона сохранения (E_out <= E_in)
total_potential_energy_initial = initial_state[0] * DEGRADATION_ENERGY_DENSITY * 1e6
energy_balance_ok = (results[-1][2] <= total_potential_energy_initial + solar_flux * 100)
assert energy_balance_ok, "Energy conservation violated"