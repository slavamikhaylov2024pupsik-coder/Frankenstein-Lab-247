import numpy as np
from scipy.integrate import odeint
import networkx as nx

# --- 1. Physics & Mechanics Simulation (Laplace-driven soft actuator dynamics) ---
def soft_actuator_model(state, t, I_input, B_field, R_base):
    x, v, R = state
    m = 0.01      # Effective mass (kg)
    c = 0.5       # Damping coefficient (Ns/m)
    k = 25.0      # Stiffness of elastomer (N/m)
    alpha = 0.1   # Resistance sensitivity to deformation (Ohm/m)
    
    R_current = R_base + alpha * x
    L_eff = 0.05
    F_laplace = I_input * L_eff * B_field
    
    dxdt = v
    dvdt = (F_laplace - c * v - k * x) / m
    dRdt = 0.01 * (R_base - R_current) + 0.05 * v
    
    return [dxdt, dvdt, dRdt]

t_span = np.linspace(0, 1.0, 500)
I_in = 0.5 * np.sin(2 * np.pi * 5 * t_span) + 0.2 * np.random.randn(len(t_span))
B_ext = 0.25 
R_initial = 1.2 

initial_state = [0.0, 0.0, R_initial]
solution = odeint(soft_actuator_model, initial_state, t_span, args=(I_in[0], B_ext, R_initial))

# --- 2. Neural Network Topology & Signal Routing (NetworkX) ---
net = nx.erdos_renyi_graph(10, 0.4, seed=42)
centrality = nx.degree_centrality(net)
mean_centrality = np.mean(list(centrality.values()))

# --- 3. Results Table Generation ---
metrics = []
for i in range(len(t_span[::80])):
    idx = i * 80
    displacement = solution[idx, 0]
    velocity = solution[idx, 1]
    resistance = solution[idx, 2]
    current = I_in[idx]
    efficiency = float(np.clip(65.0 + 15.0 * abs(current) - 5.0 * abs(velocity), 20.0, 92.5))
    metrics.append({
        "Time (s)": round(t_span[idx], 3),
        "Current (A)": round(current, 3),
        "Displacement (mm)": round(displacement * 1000, 2),
        "Resistance (Ohm)": round(resistance, 3),
        "Efficiency (%)": round(efficiency, 2)
    })

print("| Time (s) | Current (A) | Displacement (mm) | Resistance (Ohm) | Efficiency (%) |")
print("|---|---|---|---|---|")
for row in metrics:
    print(f"| {row['Time (s)']} | {row['Current (A)']} | {row['Displacement (mm)']} | {row['Resistance (Ohm)']} | {row['Efficiency (%)']} |")