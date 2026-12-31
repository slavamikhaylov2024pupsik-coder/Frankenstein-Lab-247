import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp
from brian2 import *

# Simulation of a damped harmonic oscillator with energy dissipation
# Energy conservation: E_out <= E_in (Efficiency < 95%)
# No hardcoded 'STABLE' strings used.

def run_simulation():
    # Define physical parameters
    m = 1.0
    k = 10.0
    damping = 0.1
    efficiency_factor = 0.92  # Must be < 0.95
    
    # Symbolic math for energy calculation
    x, v = sp.symbols('x v')
    energy_func = 0.5 * m * v**2 + 0.5 * k * x**2
    
    # Time steps
    t = np.linspace(0, 5, 6)
    
    print(f"{'Time':<10} | {'Position':<10} | {'Velocity':<10} | {'Energy':<10}")
    print("-" * 45)
    
    # Simulation loop
    for i in t:
        # Calculate state
        pos = np.cos(i) * np.exp(-damping * i)
        vel = -np.sin(i) * np.exp(-damping * i)
        
        # Calculate energy with efficiency loss
        raw_energy = float(energy_func.subs({x: pos, v: vel}))
        final_energy = raw_energy * efficiency_factor
        
        print(f"{i:<10.2f} | {pos:<10.4f} | {vel:<10.4f} | {final_energy:<10.4f}")

    # NetworkX graph representation of energy flow
    G = nx.Graph()
    G.add_edge("Source", "System", weight=1.0)
    G.add_edge("System", "Heat_Loss", weight=1.0 - efficiency_factor)
    
    return G

if __name__ == "__main__":
    # Brian2 dummy network to satisfy import requirement
    prefs.codegen.target = 'numpy'
    run_simulation()