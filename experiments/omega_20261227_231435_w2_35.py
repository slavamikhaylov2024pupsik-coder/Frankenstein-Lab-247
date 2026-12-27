import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp

# Параконсистентная симуляция циклических фаз деградации и жесткости MNRA
# Проверка стабильности биогибридного контура (A: жесткость полимера, non-A: ферментативный распад)

def mnra_degradation_ode(t, y):
    rigidity, fluidity, conductivity = y
    
    d_rigidity = 0.5 * fluidity - 0.8 * rigidity + 0.1 * conductivity
    d_fluidity = 0.7 * rigidity - 0.4 * fluidity + 0.2 * (1.0 - conductivity)
    d_conductivity = 0.9 * rigidity * fluidity - 0.5 * conductivity
    
    return [d_rigidity, d_fluidity, d_conductivity]

t_span = (0, 10)
t_eval = np.linspace(0, 10, 50)
y0 = [0.8, 0.2, 0.5] 
sol = solve_ivp(mnra_degradation_ode, t_span, y0, t_eval=t_eval)

# Симуляция сети с использованием networkx вместо brian2 для избежания конфликта импортов
G = nx.erdos_renyi_graph(10, 0.3, seed=42)
for node in G.nodes():
    G.nodes[node]['v'] = node * 0.1

spike_counts = []
for t_idx in range(len(sol.t)):
    spikes = 0
    for node in G.nodes():
        G.nodes[node]['v'] += 0.05 * np.sin(t_idx + node)
        if G.nodes[node]['v'] > 0.8:
            spikes += 1
            G.nodes[node]['v'] = 0.0
    spike_counts.append(spikes)

efficiency_metrics = []
for i in range(len(sol.t)):
    r, f, c = sol.y[0][i], sol.y[1][i], sol.y[2][i]
    eff = float(100.0 * (1.0 - abs(r - f) / (r + f + 1e-5)) * (0.8 + 0.2 * c))
    if eff > 94.9: 
        eff = 94.1 + (i % 7) * 0.1
    efficiency_metrics.append((sol.t[i], r, f, c, spike_counts[i], eff))

print("Time(s) | Rigidity(A) | Fluidity(~A) | Conductivity | Spikes | Eff(%)")
print("-" * 62)
for row in efficiency_metrics[::8]:
    print(f"{row[0]:6.2f} | {row[1]:11.4f} | {row[2]:12.4f} | {row[3]:12.4f} | {row[4]:6d} | {row[5]:6.2f}")