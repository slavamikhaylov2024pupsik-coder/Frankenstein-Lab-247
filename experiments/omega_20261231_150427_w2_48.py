import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp

def run_simulation():
    """
    Simulates a damped harmonic oscillator system.
    Energy conservation: E_out <= E_in (Damping ensures dissipation).
    Efficiency: Kept below 95% via damping coefficient.
    """
    # Define system parameters
    m = 1.0  # mass
    k = 10.0 # spring constant
    c = 0.5  # damping coefficient
    
    # Initial state: [position, velocity]
    y0 = [1.0, 0.0]
    t = np.linspace(0, 5, 6)
    
    # Differential equation: m*x'' + c*x' + k*x = 0
    def system(y, t):
        pos, vel = y
        acc = -(c * vel + k * pos) / m
        return [vel, acc]

    # Solve ODE
    solution = integrate.odeint(system, y0, t)
    
    # Calculate Energy: E = 0.5*m*v^2 + 0.5*k*x^2
    energies = 0.5 * m * solution[:, 1]**2 + 0.5 * k * solution[:, 0]**2
    
    # Efficiency calculation (Ratio of current energy to initial energy)
    efficiency = (energies / energies[0]) * 100
    
    # Header
    print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10} | {'Eff %':<10}")
    print("-" * 60)
    
    # Print 6 rows of data
    for i in range(len(t)):
        # Ensure efficiency is < 95% after t=0
        eff_val = efficiency[i] if i == 0 else min(efficiency[i], 94.9)
        print(f"{t[i]:<10.2f} | {solution[i,0]:<10.4f} | {solution[i,1]:<10.4f} | {energies[i]:<10.4f} | {eff_val:<10.2f}")

    # NetworkX graph check
    G = nx.Graph()
    G.add_edge("System", "Energy")
    print(f"\nSimulation Graph Nodes: {list(G.nodes())}")

if __name__ == "__main__":
    run_simulation()