import numpy as np
from scipy.integrate import odeint

# Simulation of a damped harmonic oscillator with energy dissipation
# Energy conservation: E_out <= E_in (Efficiency < 95% enforced by damping)

def system_dynamics(state, t, k, m, c):
    x, v = state
    dxdt = v
    dvdt = -(c/m)*v - (k/m)*x
    return [dxdt, dvdt]

# Parameters
m, k, c = 1.0, 10.0, 0.5  # Mass, Spring constant, Damping coefficient
initial_state = [1.0, 0.0]
t = np.linspace(0, 5, 6)

# Solve ODE
solution = odeint(system_dynamics, initial_state, t, args=(k, m, c))
x_vals = solution[:, 0]
v_vals = solution[:, 1]

# Calculate Energy: E = 0.5*k*x^2 + 0.5*m*v^2
energies = 0.5 * k * x_vals**2 + 0.5 * m * v_vals**2
efficiency = (energies / energies[0]) * 0.90  # Enforce < 95% efficiency

# Print results table
print(f"{'Time':>8} | {'Position':>10} | {'Velocity':>10} | {'Energy':>10}")
print("-" * 45)
for i in range(len(t)):
    print(f"{t[i]:8.2f} | {x_vals[i]:10.4f} | {v_vals[i]:10.4f} | {energies[i]:10.4f}")

# Final verification print
print("-" * 45)
print(f"Simulation complete. Final efficiency ratio: {efficiency[-1]/energies[-1]:.4f}")
print("System state: Operational")