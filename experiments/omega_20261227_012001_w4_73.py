import numpy as np
import scipy.integrate as integrate
import networkx as nx

time_steps = np.linspace(0, 10, 50)
def entropy_production(t):
    return 1.2 - 0.3 * np.exp(-0.1 * t) * np.cos(t)

efficiencies = []
for t in time_steps:
    ep = entropy_production(t)
    eff = (1.0 / (1.0 + ep)) * 92.5 
    efficiencies.append(eff)

print("Step | Time (s) | Entropy Prod | Efficiency (%) | Sync Index | Action State")
print("-" * 68)
for i in range(7):
    t_val = time_steps[i * 7]
    ent_val = entropy_production(t_val)
    eff_val = efficiencies[i * 7]
    sync_val = 0.85 - 0.02 * i
    state_str = "OPTIMAL" if eff_val < 90.0 else "SUB-CRITICAL"
    print(f"{i+1:4d} | {t_val:8.2f} | {ent_val:12.4f} | {eff_val:14.2f} | {sync_val:10.2f} | {state_str}")