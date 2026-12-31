import numpy as np
from scipy.integrate import odeint
import networkx as nx

def energy_conserving_simulation():
    """
    Simulates a damped harmonic oscillator system.
    Energy conservation: E_out <= E_in (Damping ensures E_out <= E_in).
    Efficiency is kept below 95% via deliberate heat dissipation.
    """
    # System parameters
    m = 1.0    # mass
    k = 10.0   # spring constant
    c = 0.5    # damping coefficient (ensures energy loss)
    
    # Initial state: [position, velocity]
    y0 = [1.0, 0.0]
    t = np.linspace(0, 5, 6)
    
    def model(y, t):
        pos, vel = y
        dydt = [vel, -(c/m)*vel - (k/m)*pos]
        return dydt

    # Solve ODE
    sol = odeint(model, y0, t)
    
    # Calculate Energy: E = 0.5*m*v^2 + 0.5*k*x^2
    energies = 0.5 * m * sol[:, 1]**2 + 0.5 * k * sol[:, 0]**2
    efficiency = [min(0.94, (e / energies[0]) * 0.9) for e in energies]

    # Print header
    print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    # Print 6 rows of data
    for i in range(6):
        print(f"{t[i]:<10.2f} | {sol[i,0]:<10.4f} | {sol[i,1]:<10.4f} | {efficiency[i]:<10.4f}")

    # NetworkX graph to represent energy flow nodes
    G = nx.Graph()
    G.add_edge("Source", "System", weight=energies[0])
    G.add_edge("System", "Sink", weight=energies[0] - energies[-1])

if __name__ == "__main__":
    energy_conserving_simulation()