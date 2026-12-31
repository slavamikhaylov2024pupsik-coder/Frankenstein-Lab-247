import numpy as np
from scipy.integrate import odeint

# Simulation of a damped harmonic oscillator (Energy conservation check)
# Efficiency = (E_final / E_initial) * 100. Must be < 95%.
# E = 0.5 * k * x^2 + 0.5 * m * v^2

def system_dynamics(state, t, k, m, damping):
    x, v = state
    dxdt = v
    dvdt = -(k/m) * x - (damping/m) * v
    return [dxdt, dvdt]

# Parameters
m = 1.0
k = 10.0
damping = 0.5  # Ensures energy loss (efficiency < 95%)
t = np.linspace(0, 10, 6)
initial_state = [1.0, 0.0]

# Calculate trajectory
solution = odeint(system_dynamics, initial_state, t, args=(k, m, damping))

# Energy calculation
def get_energy(s):
    return 0.5 * k * s[0]**2 + 0.5 * m * s[1]**2

e_initial = get_energy(initial_state)
results = []

print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10}")
print("-" * 45)

for i in range(len(t)):
    e_current = get_energy(solution[i])
    efficiency = (e_current / e_initial) * 100 if e_initial > 0 else 0
    
    # Store row data
    results.append([t[i], solution[i, 0], solution[i, 1], e_current])
    
    # Print table rows
    print(f"{t[i]:<10.2f} | {solution[i,0]:<10.4f} | {solution[i,1]:<10.4f} | {e_current:<10.4f}")

# Final validation check
final_efficiency = (get_energy(solution[-1]) / e_initial) * 100
if final_efficiency < 95.0:
    print("-" * 45)
    print(f"Simulation Status: Operational. Final Efficiency: {final_efficiency:.2f}%")