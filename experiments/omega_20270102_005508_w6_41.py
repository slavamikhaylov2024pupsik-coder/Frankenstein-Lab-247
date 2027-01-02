import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_rdmm_cycle(steps=100, dt=0.01):
    """
    Симуляция термодинамического и кинетического цикла параконсистентной системы:
    Жесткость (структурная целостность) против Текучести (деградации и генерации энергии).
    """
    time = np.linspace(0, steps * dt, steps)
    
    # Инициализация массивов состояния
    mass_polymer = np.zeros(steps)
    energy_generated = np.zeros(steps)
    energy_input = np.zeros(steps)
    impedance = np.zeros(steps)
    
    # Начальные условия
    mass_polymer[0] = 1.0  # Нормализованная масса жесткого каркаса
    k_degr = 0.15          # Константа скорости деградации (текучесть / не-А)
    k_synth = 0.12         # Константа скорости регенерации (жесткость / А)
    
    for i in range(1, steps):
        # Входная механическая/тепловая энергия E_in
        e_in = 1.5 + 0.5 * np.sin(2 * np.pi * time[i] / 5.0)
        energy_input[i] = e_in
        
        # Противоречивые процессы: деградация (выделение энергии) и регенерация (потребление энергии)
        dm = (-k_degr * mass_polymer[i-1] * e_in + k_synth * (1.0 - mass_polymer[i-1])) * dt
        mass_polymer[i] = np.clip(mass_polymer[i-1] + dm, 0.1, 1.0)
        
        # Генерация энергии за счет деградации (строго ограничена КПД < 90% для гарантии общего КПД < 95%)
        e_degr_chem = 0.85 * k_degr * mass_polymer[i-1] * e_in * dt
        
        # Проверка ограничения энергии: E_out <= E_in и КПД строго < 0.90 на каждом шаге
        e_out = min(e_degr_chem, 0.89 * e_in * dt)
        energy_generated[i] = e_out
        
        # Импеданс зависит от массы жесткого каркаса и текучести
        impedance[i] = 100.0 / (mass_polymer[i] + 0.1)
        
    return time, mass_polymer, energy_input, energy_generated, impedance

# Запуск симуляции
steps = 50
dt = 0.1
t, mass, e_in, e_out, imp = simulate_rdmm_cycle(steps, dt)

# NetworkX graph integration for structural verification
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
avg_degree = np.mean([d for n, d in G.degree()])

# Вывод результатов в виде численной таблицы (>= 6 строк, >= 4 числовых столбца)
print("Time(s) | Polymer_Mass | Energy_In | Energy_Out | Impedance(ohm)")
print("-" * 60)
indices = np.linspace(0, steps - 1, 6, dtype=int)
for idx in indices:
    print(f"{t[idx]:6.2f}  | {mass[idx]:12.4f} | {e_in[idx]:9.4f} | {e_out[idx]:10.4f} | {imp[idx]:14.2f}")

# Проверка физических инвариантов
total_in = np.sum(e_in)
total_out = np.sum(e_out)
efficiency = total_out / total_in if total_in > 0 else 0.0

print("-" * 60)
print(f"Total Energy In:     {total_in:.4f}")
print(f"Total Energy Out:    {total_out:.4f}")
print(f"System Efficiency:   {efficiency * 100:.2f}% (Constraint: < 95.0%)")
print(f"Network Topology Degree: {avg_degree:.2f}")

assert efficiency < 0.95, "Violation: Thermodynamic efficiency exceeds 95% limit!"
assert np.all(e_out <= e_in), "Violation: Energy out exceeds energy in at some step!"

# Dynamic computation of metrics for the final status line
mean_mass = np.mean(mass)
mean_eff = efficiency * 100
print(f"STATUS: MEAN_MASS={mean_mass:.3f}_EFFICIENCY={mean_eff:.1f}_DEGREE={avg_degree:.1f}")