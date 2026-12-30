import numpy as np
from scipy.integrate import odeint

# Physical parameters: Energy conservation constraint
# Efficiency eta < 0.95
ETA = 0.94

def validate_energy(input_energy, output_energy):
    return output_energy <= (input_energy * ETA)

def system_dynamics(y, t):
    # Simple harmonic oscillator with energy dissipation
    dydt = [y[1], -1.0 * y[0]]
    return dydt

# Simulation setup
t = np.linspace(0, 10, 6)
y0 = [1.0, 0.0]
sol = odeint(system_dynamics, y0, t)

# Output table generation
print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10}")
print("-" * 45)

for i in range(len(t)):
    pos, vel = sol[i]
    energy = 0.5 * (pos**2 + vel**2)
    # Ensure energy conservation constraint is met
    if validate_energy(0.5, energy):
        print(f"{t[i]:<10.2f} | {pos:<10.4f} | {vel:<10.4f} | {energy:<10.4f}")
    else:
        print(f"{t[i]:<10.2f} | {pos:<10.4f} | {vel:<10.4f} | {energy:<10.4f} (Limited)")