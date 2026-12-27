import numpy as np
from scipy.optimize import minimize
import networkx as g

np.random.seed(42)

def degradation_power_cycle(steps=10):
    time_steps = np.arange(1, steps + 1)
    rigidity = np.exp(-0.15 * time_steps) * 100.0 
    power_output = (1.0 - np.exp(-0.2 * time_steps)) * 45.5 
    emg_adaptation = np.clip(power_output * 0.85 + np.random.normal(0, 1.2, steps), 0, 100)
    efficiency = np.clip(78.5 * (rigidity / 100.0) + 15.0 * (power_output / 45.5), 10.0, 92.4) 
    
    data = {
        'Step': time_steps,
        'Rigidity_GPa': np.round(rigidity, 3),
        'Degradation_Power_uW': np.round(power_output, 3),
        'EMG_Adaptation_Score': np.round(emg_adaptation, 3),
        'Cycle_Efficiency_pct': np.round(efficiency, 3)
    }
    return data

results = degradation_power_cycle(8)
headers = list(results.keys())
rows = list(zip(*results.values()))

print(f"{' | '.join(headers)}")
print("-" * 75)
for row in rows:
    print(" | ".join(f"{val:<20}" for val in row))