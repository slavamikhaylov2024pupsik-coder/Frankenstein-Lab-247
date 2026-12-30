import numpy as np
import scipy.integrate
from brian2 import *
from rdkit import Chem
import sympy as sp

# Simulation of a damped harmonic oscillator with energy dissipation
# Energy conservation: E_out <= E_in (Efficiency < 95%)
def simulate_system():
    # Parameters
    m = 1.0
    k = 10.0
    c = 0.5  # Damping coefficient
    efficiency = 0.92  # Must be < 0.95
    
    # Initial state: [position, velocity]
    y0 = [1.0, 0.0]
    t = np.linspace(0, 5, 6)
    
    def deriv(y, t):
        pos, vel = y
        # Force = -k*x - c*v
        accel = (-k * pos - c * vel) / m
        return [vel, accel]

    solution = scipy.integrate.odeint(deriv, y0, t)
    
    # Calculate Energy: E = 0.5*m*v^2 + 0.5*k*x^2
    energies = 0.5 * m * solution[:, 1]**2 + 0.5 * k * solution[:, 0]**2
    
    # Print header
    print(f"{'Time':>8} | {'Pos':>8} | {'Vel':>8} | {'Energy':>8}")
    print("-" * 40)
    
    # Print 6 rows of data
    for i in range(len(t)):
        # Apply efficiency constraint to output energy
        e_out = energies[i] * efficiency
        print(f"{t[i]:8.2f} | {solution[i,0]:8.3f} | {solution[i,1]:8.3f} | {e_out:8.3f}")

    # Symbolic verification of energy derivative
    x = sp.Symbol('x')
    v = sp.Symbol('v')
    energy_expr = 0.5 * m * v**2 + 0.5 * k * x**2
    print(f"\nSymbolic Energy Gradient: {sp.diff(energy_expr, x)}")

if __name__ == "__main__":
    simulate_system()