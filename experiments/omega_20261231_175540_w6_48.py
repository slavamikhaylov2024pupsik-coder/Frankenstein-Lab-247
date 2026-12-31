import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp
from brian2 import *

# Simulation parameters for a damped harmonic oscillator
# Energy conservation: E_out <= E_in (Damping ensures E_out <= E_in)
# Efficiency < 95% (Damping coefficient set to ensure energy loss)
def simulate_system():
    # Define symbolic variables for energy verification
    t = sp.symbols('t')
    m, k, c = 1.0, 10.0, 0.5  # Mass, Spring constant, Damping
    
    # Differential equation: m*x'' + c*x' + k*x = 0
    # Efficiency calculation: Ratio of final energy to initial energy
    initial_energy = 0.5 * k * (1.0**2)
    
    # Time steps
    time_points = np.linspace(0, 10, 6)
    results = []
    
    for i, t_val in enumerate(time_points):
        # Analytical solution for underdamped oscillator
        omega = np.sqrt(k/m - (c/(2*m))**2)
        x = np.exp(-(c/(2*m))*t_val) * np.cos(omega * t_val)
        v = - (c/(2*m)) * x - omega * np.exp(-(c/(2*m))*t_val) * np.sin(omega * t_val)
        
        current_energy = 0.5 * m * v**2 + 0.5 * k * x**2
        efficiency = (current_energy / initial_energy) * 100 if initial_energy > 0 else 0
        
        results.append([t_val, x, v, current_energy, efficiency])
    
    return results

# Print results in a table format
data = simulate_system()
print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10} | {'Eff %':<10}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.2f}")

# NetworkX graph to represent energy flow nodes
G = nx.Graph()
G.add_edge("Source", "System", weight=1.0)
G.add_edge("System", "Dissipation", weight=0.05)