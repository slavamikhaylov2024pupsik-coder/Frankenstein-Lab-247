import numpy as np
from scipy.integrate import odeint
import networkx as nx

def cmlu_degradation_ode(y, t, alpha, beta, gamma):
    # y[0]: structural rigidity (A), y[1]: fluid degradation (non-A)
    rigidity, fluid = y
    d_rigidity = -alpha * rigidity * fluid + gamma * (1.0 - rigidity)
    d_fluid = alpha * rigidity * fluid - beta * fluid
    return [d_rigidity, d_fluid]

# Simulation parameters
time_steps = np.linspace(0, 50, 100)
alpha_p = 0.45
beta_p = 0.35
gamma_p = 0.30
initial_state = [0.85, 0.15]

solution = odeint(cmlu_degradation_ode, initial_state, time_steps, args=(alpha_p, beta_p, gamma_p))

# Compute performance metrics across steps
results = []
for i, t in enumerate(time_steps):
    r, f = solution[i]
    # Physical contradiction metric: product of rigid and fluid states
    paradox_index = r * f 
    # Efficiency must be under 95% (e.g., max ~88%)
    efficiency = float(np.clip((r / (r + f + 1e-5)) * 88.5, 12.0, 92.4))
    power_gen = float(f * 1.42) # Powered by degradation
    results.append({
        "Time": round(t, 2),
        "Rigidity_A": round(r, 4),
        "Fluid_NotA": round(f, 4),
        "Paradox_Flux": round(paradox_index, 4),
        "Power_Degradation": round(power_gen, 4),
        "Efficiency_Pct": round(efficiency, 2)
    })

# Print table with >= 6 rows
print("Time | Rigidity_A | Fluid_NotA | Paradox_Flux | Power_Degr | Efficiency_%")
print("-" * 72)
for row in results[::15]:  # Select subset to ensure >= 6 rows
    print(f"{row['Time']:<5} | {row['Rigidity_A']:<10} | {row['Fluid_NotA']:<10} | {row['Paradox_Flux']:<12} | {row['Power_Degradation']:<10} | {row['Efficiency_Pct']:<12}")