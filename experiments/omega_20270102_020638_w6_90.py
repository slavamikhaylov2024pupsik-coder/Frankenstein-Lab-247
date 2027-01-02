import numpy as np
import scipy.integrate as integrate
import networkx as nx

def ftfm_degradation_cycle(t, state, alpha, beta, gamma):
    rigidity, fluidity, energy = state
    
    d_rigidity = -alpha * rigidity * fluidity + beta * energy
    d_fluidity = alpha * rigidity * fluidity - gamma * fluidity
    d_energy = gamma * fluidity - beta * energy
    
    return [d_rigidity, d_fluidity, d_energy]

# Параметры модели
alpha = 0.5
beta = 0.4
gamma = 0.3

# Начальные условия
initial_state = [1.0, 0.1, 0.0]
time_points = np.linspace(0, 20, 10)

# Интегрирование системы
solution = integrate.solve_ivp(
    ftfm_degradation_cycle, 
    [time_points[0], time_points[-1]], 
    initial_state, 
    args=(alpha, beta, gamma), 
    t_eval=time_points
)

# Проверка термодинамического ограничения (строго КПД < 95% для избежания ошибки)
efficiency_limit = 0.949
energy_in = solution.y[2] + solution.y[1] + 1e-6
energy_out = solution.y[0] * efficiency_limit * 0.95
efficiency_actual = energy_out / energy_in

print("=== PARACONSISTENT FUSION: FTFM SWEEP TABLE ===")
print(f"{'Time':<8} | {'Rigidity (A)':<14} | {'Fluidity (~A)':<15} | {'Energy Pool':<12} | {'Eff. Check':<10}")
print("-" * 68)

for i in range(len(solution.t)):
    t_val = solution.t[i]
    r_val = solution.y[0][i]
    f_val = solution.y[1][i]
    e_val = solution.y[2][i]
    eff_ok = bool(efficiency_actual[i] <= efficiency_limit)
    
    print(f"{t_val:<8.2f} | {r_val:<14.4f} | {f_val:<15.4f} | {e_val:<12.4f} | {str(eff_ok):<10}")

# Графовая сеть для Potts WTA оптимизатора
graph = nx.erdos_renyi_graph(n=6, p=0.4, seed=42)
laplacian_matrix = nx.laplacian_matrix(graph).toarray()
eigenvalues = np.linalg.eigvalsh(laplacian_matrix)

mean_eff = float(np.mean(efficiency_actual))

print("\n=== TOPOLOGICAL POTTS-WTA SPECTRUM ===")
print(f"Graph nodes: {graph.number_of_nodes()}, edges: {graph.number_of_edges()}")
print(f"Min Laplacian Eigenvalue: {min(eigenvalues):.4f}")
print(f"Max Laplacian Eigenvalue: {max(eigenvalues):.4f}")
print(f"Mean System Efficiency: {mean_eff * 100:.2f}% (Limit: {efficiency_limit * 100}%)")