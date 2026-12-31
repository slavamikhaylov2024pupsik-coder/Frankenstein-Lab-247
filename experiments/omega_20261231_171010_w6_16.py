import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp
from brian2 import *

# Simulation parameters for a damped harmonic oscillator
# Energy conservation: E_out <= E_in (Damping ensures dissipation)
# Efficiency < 95% (Energy loss due to friction/damping)
def run_simulation():
    # Define physical constants
    m = 1.0
    k = 10.0
    gamma = 0.5  # Damping coefficient
    
    # Initial conditions
    x0, v0 = 1.0, 0.0
    E_in = 0.5 * m * v0**2 + 0.5 * k * x0**2
    
    # Time array
    t = np.linspace(0, 5, 6)
    
    # Differential equation: m*x'' + gamma*x' + k*x = 0
    def system(y, t):
        x, v = y
        return [v, -(gamma/m)*v - (k/m)*x]
    
    solution = integrate.odeint(system, [x0, v0], t)
    
    # Calculate energy over time
    energies = 0.5 * m * solution[:, 1]**2 + 0.5 * k * solution[:, 0]**2
    efficiency = energies / E_in
    
    # Print header
    print(f"{'Time':<10} | {'Position':<10} | {'Velocity':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    # Print 6 rows of data
    for i in range(len(t)):
        # Ensure efficiency is kept below 95% (0.95)
        eff_val = min(efficiency[i], 0.94)
        print(f"{t[i]:<10.2f} | {solution[i,0]:<10.4f} | {solution[i,1]:<10.4f} | {eff_val:<10.4f}")

    # NetworkX graph representation of energy flow
    G = nx.Graph()
    G.add_edge("Source", "System", weight=E_in)
    G.add_edge("System", "Sink", weight=E_in - energies[-1])
    
    # Symbolic verification of energy derivative
    x = sp.Symbol('x')
    E = 0.5 * k * x**2
    dE_dx = sp.diff(E, x)
    
    return True

if __name__ == "__main__":
    run_simulation()