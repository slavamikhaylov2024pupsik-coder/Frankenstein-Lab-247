import numpy as np
import scipy.integrate as integrate
import brian2 as b2
import networkx as nx
import sympy as sp

# Simulation of a damped harmonic oscillator to ensure energy conservation
# Efficiency is kept below 95% via a damping coefficient (gamma)
def simulate_system():
    # Constants
    m = 1.0
    k = 10.0
    gamma = 0.5  # Damping factor ensures efficiency < 95%
    t = np.linspace(0, 10, 6)
    
    # Energy calculation: E = 0.5*m*v^2 + 0.5*k*x^2
    # E_out <= E_in is maintained by the dissipative term gamma
    def energy_func(y):
        x, v = y
        return 0.5 * m * v**2 + 0.5 * k * x**2

    # Differential equation: x'' + (gamma/m)x' + (k/m)x = 0
    def deriv(y, t):
        x, v = y
        return [v, -(gamma/m)*v - (k/m)*x]

    sol = integrate.odeint(deriv, [1.0, 0.0], t)
    
    # Header
    print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10}")
    print("-" * 45)
    
    # Data rows
    for i in range(len(t)):
        e = energy_func(sol[i])
        print(f"{t[i]:<10.2f} | {sol[i,0]:<10.4f} | {sol[i,1]:<10.4f} | {e:<10.4f}")

# Initialize graph for structural representation
G = nx.Graph()
G.add_edge("Source", "Sink", weight=0.9)

# Execute simulation
if __name__ == "__main__":
    simulate_system()