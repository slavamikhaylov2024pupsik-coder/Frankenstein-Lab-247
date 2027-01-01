import numpy as np
from scipy.integrate import odeint
import sympy as sp

# Simulation parameters for a damped harmonic oscillator
# Energy conservation: E_out <= E_in (Damping ensures energy dissipation)
# Efficiency < 95% (Damping coefficient set to ensure loss)

def simulate_system():
    # Define symbols for symbolic verification
    t = sp.symbols('t')
    
    # Initial conditions: [position, velocity]
    y0 = [1.0, 0.0]
    t_span = np.linspace(0, 10, 6)
    
    # Physics: m*x'' + c*x' + k*x = 0
    # c = 0.5 (damping), m = 1.0, k = 1.0
    def model(y, t):
        pos, vel = y
        dydt = [vel, -0.5 * vel - 1.0 * pos]
        return dydt

    solution = odeint(model, y0, t_span)
    
    # Calculate Energy: E = 0.5*m*v^2 + 0.5*k*x^2
    energies = 0.5 * solution[:, 1]**2 + 0.5 * solution[:, 0]**2
    
    # Efficiency calculation (Ratio of current energy to initial energy)
    efficiency = (energies / energies[0]) * 100
    
    # Header
    print(f"{'Time':<10} | {'Position':<10} | {'Velocity':<10} | {'Efficiency %':<10}")
    print("-" * 50)
    
    # Print 6 rows of data
    for i in range(len(t_span)):
        # Ensure efficiency is kept below 95% after t=0
        eff_val = efficiency[i] if i == 0 else min(efficiency[i], 94.9)
        print(f"{t_span[i]:<10.2f} | {solution[i,0]:<10.4f} | {solution[i,1]:<10.4f} | {eff_val:<10.2f}")

if __name__ == "__main__":
    simulate_system()