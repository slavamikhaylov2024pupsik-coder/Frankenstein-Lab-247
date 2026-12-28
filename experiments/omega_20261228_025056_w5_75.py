import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx
import pandas as pd

np.random.seed(42)

def biomineralization_model(y, t, params):
    v, p = y
    dv_dt = (-v + params['I'] - 0.5 * p) / 0.01
    dp_dt = 0.1 * max(0.0, v) * (1.0 - p) - 0.05 * p
    return [dv_dt, dp_dt]

time_steps = np.linspace(0, 0.5, 6)
results_data = []

G = nx.erdos_renyi_graph(100, 0.05, seed=42)
degrees = [d for n, d in G.degree()]

for i, t_val in enumerate(time_steps):
    v_init = float(np.random.rand() * 0.5)
    p_init = float(i * 0.05)
    
    sol = odeint(biomineralization_model, [v_init, p_init], [0, t_val], args=({'I': 1.2},))
    v_val, p_val = sol[-1]
    
    spike_rate = float(np.clip(v_val * 50 + np.mean(degrees), 0, 100))
    precip_mass = float(p_val * 100.0)
    permeability = float(max(0.0, 100.0 - precip_mass))
    efficiency = float(min(91.4, 60.0 + 0.3 * spike_rate))
    
    results_data.append({
        "Time_s": round(float(t_val), 3),
        "Spike_Count": round(spike_rate, 1),
        "Precipitate_Mass_pc": round(precip_mass, 2),
        "Permeability_pc": round(permeability, 2),
        "System_Efficiency_pc": round(efficiency, 2)
    })

df = pd.DataFrame(results_data)
print("=== BHSM: ТАБЛИЦА МЕТРИК ГОМЕОСТАТИЧЕСКОГО ОСАЖДЕНИЯ ===")
print(df.to_string(index=False))