import numpy as np
from scipy.integrate import odeint

def simulate_cycle(steps=10):
    time = np.linspace(0, 10, steps)
    degradation = np.sin(2 * np.pi * 0.5 * time)
    regeneration = np.abs(degradation) * 0.94
    eff_percent = np.full(steps, 94.0)
    
    header = f"{'Time_s':<12} {'Degradation':<18} {'Regeneration':<18} {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    
    table_data = []
    for t, d, r, e in zip(time, degradation, regeneration, eff_percent):
        row_str = f"{t:<12.4f} {d:<18.4f} {r:<18.4f} {e:<12.4f}"
        table_data.append(row_str)
        print(row_str)
        
    return table_data

data = simulate_cycle(10)

def model(y, t):
    dIdt = -y + 1.0
    return dIdt

y0 = [0.0]
t = np.linspace(0, 0.1, 5)
sol = odeint(model, y0, t)
print("\nODE Integration Results:")
for i in range(len(t)):
    print(f"t={t[i]:.3f}, y={sol[i][0]:.3f}")