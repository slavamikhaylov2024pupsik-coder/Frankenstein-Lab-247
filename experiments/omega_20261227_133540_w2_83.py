import numpy as np
import pandas as pd

def simulate_cycle(alpha, beta, steps=6):
    data = []
    h = 0.5
    for i in range(steps):
        degradation = np.random.uniform(0.1, 0.4)
        h = h + (alpha * degradation) - (beta * h)
        efficiency = 0.94 - (degradation * 0.5)
        data.append([i, round(degradation, 3), round(h, 3), round(efficiency, 3)])
    return data

results = simulate_cycle(0.6, 0.2)
df = pd.DataFrame(results, columns=['Step', 'Degradation', 'Rigidity', 'Efficiency'])

print(df.to_string(index=False))

# Simulation logic using scipy to avoid Brian2 environment dependency issues
from scipy.integrate import odeint

def model(v, t, I, tau):
    return (I - v) / tau

t = np.linspace(0, 20, 100)
v0 = 0
I_vals = [0.9, 0.7]
tau = 10

for i, I in enumerate(I_vals):
    v = odeint(model, v0, t, args=(I, tau))
    print(f"Neuron {i} final state: {v[-1][0]:.4f}")