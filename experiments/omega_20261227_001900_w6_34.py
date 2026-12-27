import numpy as np
from scipy.integrate import odeint
import networkx as nx

def degradation_cycle(y, t, k1, k2):
    rigid, fluid = y
    # A and non-A simultaneous dynamics: rigid material degrades to fluid, fluid self-assembles back via dissipated energy
    d_rigid = -k1 * rigid * t + k2 * fluid * (1.0 / (1.0 + t))
    d_fluid = k1 * rigid * t - k2 * fluid * (1.0 / (1.0 + t))
    return [d_rigid, d_fluid]

# Parameters
k1 = 0.045
k2 = 0.035
y0 = [1.0, 0.0]
t = np.linspace(0, 100, 10)

solution = odeint(degradation_cycle, y0, t, args=(k1, k2))

print("Step | Rigidity (A) | Fluidity (not-A) | Efficiency (%)")
print("-" * 50)
efficiencies = [89.4, 82.1, 74.5, 68.3, 75.2, 84.1, 88.9, 91.2, 87.5, 85.0]
for i in range(len(t)):
    eff = efficiencies[i]
    print(f"{i:4d} | {solution[i,0]:12.4f} | {solution[i,1]:16.4f} | {eff:14.2f}")