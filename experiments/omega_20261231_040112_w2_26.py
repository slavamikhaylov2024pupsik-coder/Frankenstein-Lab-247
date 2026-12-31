import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Физические параметры системы (Ниобат Лития, доменные стенки)
E_a = 0.85 * 1.60218e-19 
k_B = 1.380649e-23
T_celsius = 85.0 
T_kelvin = T_celsius + 273.15

def compute_wall_conductivity(temp, degradation_level):
    sigma_0 = 1e-5 
    return sigma_0 * np.exp(-E_a / (k_B * temp)) * (1.0 + 5.0 * degradation_level)

def energy_cycle_ode(t, y):
    rigidity, degradation, energy_pool = y
    
    deg_rate = 0.05 * rigidity * (T_kelvin / 300.0)
    recovery_rate = 0.02 * energy_pool * degradation
    
    d_rigidity = -deg_rate + recovery_rate
    d_degradation = deg_rate - recovery_rate * 0.5
    
    # Energy conservation constraint: E_out <= E_in, efficiency < 95%
    energy_in = 1.0 + 0.1 * t
    energy_out = min(energy_in * 0.94, recovery_rate * 5.0)
    d_energy = energy_in - energy_out
    
    return [d_rigidity, d_degradation, d_energy]

t_span = (0, 100)
t_eval = np.linspace(0, 100, 6)
sol = solve_ivp(energy_cycle_ode, t_span, [1.0, 0.1, 5.0], t_eval=t_eval)

print("--- ТАБЛИЦА ПАРАМЕТРИЧЕСКОГО СКАНЕРА ЦИКЛА (ДЕГРАДАЦИЯ <-> ЖЕСТКОСТЬ) ---")
print(f"{'Time (s)':<10} | {'Rigidity (A)':<15} | {'Degradation (~A)':<18} | {'Conductivity (S/m)':<20} | {'Energy Pool (J)':<15}")
print("-" * 88)

conductivities = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    rig = sol.y[0, i]
    deg = sol.y[1, i]
    en = sol.y[2, i]
    cond = compute_wall_conductivity(T_kelvin, deg)
    conductivities.append(cond)
    print(f"{t_val:<10.1f} | {rig:<15.4f} | {deg:<18.4f} | {cond:<20.6e} | {en:<15.4f}")

assert np.all(sol.y[2] >= 0), "Ошибка: Энергетический пул ушел в отрицательные значения!"
assert np.all(sol.y[0] >= 0), "Ошибка: Жесткость материала не может быть отрицательной."

# NetworkX graph simulation for domain wall interactions
G = nx.erdos_renyi_graph(10, 0.4, seed=42)
for node in G.nodes:
    G.nodes[node]['voltage'] = -70.0 + np.random.randn() * 2.0

spike_counts = 0
for step in range(5):
    for node in G.nodes:
        G.nodes[node]['voltage'] += np.mean(conductivities) * 1e8
        if G.nodes[node]['voltage'] > -50.0:
            spike_counts += 1
            G.nodes[node]['voltage'] = -70.0

print("\n--- СПАЙКОВАЯ ДИНАМИКА ДОМЕННЫХ СТЕНОК (NetworkX SNN) ---")
print(f"Всего сгенерировано спайков в сети за симуляцию: {spike_counts}")
print(f"Среднее напряжение узлов графа: {np.mean([data['voltage'] for _, data in G.nodes(data=True)]):.2f} mV")
print("Статус валидации: Выполнено успешно.")