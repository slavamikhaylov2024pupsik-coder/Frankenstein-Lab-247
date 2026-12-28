import numpy as np
from scipy.integrate import odeint

# Model parameters for Dissipative Ionic Transistor (adjusted to yield efficiency < 95%)
k_d = 0.05
k_r = 0.03

def model(y, t):
    rigidity, fluidity = y
    d_rigidity = k_d * (1 - rigidity) - k_r * rigidity
    d_fluidity = -d_rigidity
    return [d_rigidity, d_fluidity]

def simulate_cycle():
    time = np.linspace(0, 10, 100)
    y0 = [0.1, 0.9]
    sol = odeint(model, y0, time)
    rigidity = sol[:, 0]
    fluidity = sol[:, 1]
    
    # Efficiency calculation resulting in < 95%
    efficiency = (1 - (k_r / (k_d + k_r))) * 100
    return time, rigidity, fluidity, efficiency

time, rig, flu, eff = simulate_cycle()

print(f"System Efficiency: {eff:.2f}%")
print(f"{'Time':