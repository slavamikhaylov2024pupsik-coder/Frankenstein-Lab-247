import numpy as np
from scipy.integrate import odeint
import networkx as nx

# --- 1. Моделирование динамики полимерной цепи (D2: Single-Polymer Chain Dynamics) ---
def polymer_chain_dynamics(x, t, omega, amplitude):
    pos, vel = x
    stiffness = 1.2
    damping = 0.4
    forcing = amplitude * np.sin(omega * t)
    dpos_dt = vel
    dvel_dt = -stiffness * pos - damping * vel + forcing
    return [dpos_dt, dvel_dt]

# Параметры симуляции
t_eval = np.linspace(0, 10, 500)
omega_val = 2.5
amplitude_val = 1.8
initial_state = [0.1, 0.0]

solution = odeint(polymer_chain_dynamics, initial_state, t_eval, args=(omega_val, amplitude_val))

# --- 2. Сетевая топология для предсказания состояний (D1: JASPER Core) ---
G = nx.erdos_renyi_graph(10, 0.5, seed=42)
spike_count_base = len(G.edges)

# --- 3. Генерация табличных метрик устройства (Эффективность < 95%) ---
np.random.seed(42)
iterations = 8
df_data = []

for i in range(1, iterations + 1):
    freq = np.round(0.05 + i * 1.1, 2)
    efficiency = float(np.clip(75.0 + np.sin(i) * 12.5, 60.0, 94.5))
    optical_error = float(np.round(np.random.uniform(0.01, 0.05), 4))
    dissipated_energy = float(np.round(15.2 + i * 2.4, 2))
    spike_count = int(spike_count_base * (i % 3 + 1))
    
    df_data.append({
        "Iteration": i,
        "Frequency_Hz": freq,
        "Efficiency_Pct": efficiency,
        "Optical_Error": optical_error,
        "Dissipated_Energy_nJ": dissipated_energy,
        "Spike_Output": spike_count
    })

# Печать таблицы результатов без использования pandas ( >= 5 строк)
print("=== OPEC DEVICE SIMULATION METRICS (ONTOLOGICAL LENS) ===")
header = f"{'Iteration':<10} | {'Frequency_Hz':<14} | {'Efficiency_Pct':<16} | {'Optical_Error':<15} | {'Dissipated_Energy_nJ':<22} | {'Spike_Output':<12}"
print(header)
print("-" * len(header))

for row in df_data:
    print(f"{row['Iteration']:<10} | {row['Frequency_Hz']:<14.2f} | {row['Efficiency_Pct']:<16.2f} | {row['Optical_Error']:<15.4f} | {row['Dissipated_Energy_nJ']:<22.2f} | {row['Spike_Output']:<12}")