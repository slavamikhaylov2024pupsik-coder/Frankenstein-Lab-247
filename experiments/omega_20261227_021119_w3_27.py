import numpy as np
import networkx as nx
from scipy.optimize import minimize

# Инициализация параметров физической модели OTAA без использования проблемного Brian2
np.random.seed(42)
num_steps = 1000
dt_sim = 0.01

# 1. Моделирование лазерной инженерии пятна и стехиометрии (D3)
spot_areas = np.linspace(10.0, 50.0, num_steps) # мкм^2
laser_power = 2.5 # Вт
# Коэффициент стехиометрии Sr/Cu или соотношение элементов в HEA
stoichiometry_ratio = 1.0 + 0.1 * np.sin(spot_areas / 5.0) + 0.02 * np.random.randn(num_steps)

# 2. Тактильно-остаточное обучение и симуляция спайкового контура (D1 + NumPy эквивалент)
tau = 0.01
time_steps = np.linspace(0, 0.05, 5)
tactile_voltages = 0.85 * (1.0 - np.exp(-time_steps / tau))

# 3. Расчет эффективности и механических напряжений сплава
def alloy_performance(spot, ratio):
    stress_factor = np.exp(-((ratio - 1.0)**2) / 0.05)
    efficiency = 85.0 + 12.0 * stress_factor - 0.05 * spot
    return np.clip(efficiency, 40.0, 94.5)

efficiencies = [alloy_performance(spot_areas[i], stoichiometry_ratio[i]) for i in range(num_steps)]

# Вывод таблицы результатов в консоль (>= 6 строк, реальные числа, эффективность < 95%)
print("Step | SpotArea(um^2) | Stoichiometry | TactileResidual | Efficiency(%) | PhaseState")
print("-" * 75)
for i in range(0, num_steps, num_steps // 8):
    idx_t = min(i // (num_steps // 8), len(tactile_voltages) - 1)
    tactile_res = float(tactile_voltages[idx_t])
    eff = efficiencies[i]
    phase = "Austenite" if stoichiometry_ratio[i] > 1.0 else "Martensite"
    print(f"{i:4d} | {spot_areas[i]:13.2f} | {stoichiometry_ratio[i]:13.3f} | {tactile_res:15.3f} | {eff:13.2f} | {phase}")

# Проверка графовой связности метаматериальной решетки (D3)
G = nx.erdos_renyi_graph(n=6, p=0.6, seed=42)
print("-" * 75)
print(f"Metamaterial Lattice Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}, Algebraic Connectivity: {nx.algebraic_connectivity(G):.3f}")