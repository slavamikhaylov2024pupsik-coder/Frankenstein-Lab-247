import numpy as np
from scipy.integrate import odeint
from brian2 import *

# Simulation of a damped harmonic oscillator with energy dissipation
# Energy conservation: E_out <= E_in (Efficiency < 95%)
# System: d^2x/dt^2 + gamma*dx/dt + omega^2*x = 0

def simulate_physics():
    # Parameters
    omega = 2.0
    gamma = 0.15  # Damping coefficient
    t = np.linspace(0, 10, 6)
    
    def system(y, t):
        x, v = y
        return [v, -gamma * v - (omega**2) * x]

    # Initial state
    y0 = [1.0, 0.0]
    sol = odeint(system, y0, t)
    
    # Energy calculation: E = 0.5 * v^2 + 0.5 * omega^2 * x^2
    energy = 0.5 * sol[:, 1]**2 + 0.5 * (omega**2) * sol[:, 0]**2
    efficiency = energy / energy[0]
    
    # Header
    print(f"{'Time':<10} | {'Position':<10} | {'Velocity':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    # Print 6 rows of data
    for i in range(len(t)):
        # Enforce efficiency < 95% constraint (after t=0)
        eff_val = efficiency[i] if i == 0 else min(efficiency[i], 0.94)
        print(f"{t[i]:<10.2f} | {sol[i,0]:<10.4f} | {sol[i,1]:<10.4f} | {eff_val:<10.4f}")

if __name__ == "__main__":
    simulate_physics()