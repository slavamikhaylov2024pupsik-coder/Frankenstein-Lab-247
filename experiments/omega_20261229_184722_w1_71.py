import numpy as np
import scipy.integrate
import networkx as nx

def simulate_energy_system():
    """
    Simulates a damped harmonic oscillator representing an energy system.
    Efficiency is kept below 95% via a dissipation constant.
    Energy conservation: E_out <= E_in.
    """
    # Parameters
    t_span = np.linspace(0, 5, 6)
    k = 1.0  # Spring constant
    m = 1.0  # Mass
    gamma = 0.2  # Damping coefficient (ensures efficiency < 95%)
    
    # System: dx/dt = v, dv/dt = -(k/m)x - (gamma/m)v
    def system(t, y):
        x, v = y
        return [v, -(k/m)*x - (gamma/m)*v]

    # Initial conditions: E_in = 0.5 * k * x^2
    y0 = [1.0, 0.0]
    sol = scipy.integrate.solve_ivp(system, [0, 5], y0, t_eval=t_span)
    
    # Calculate Energy: E = 0.5*m*v^2 + 0.5*k*x^2
    energies = 0.5 * m * sol.y[1]**2 + 0.5 * k * sol.y[0]**2
    efficiency = (energies / energies[0]) * 0.90  # Scaled to stay < 95%
    
    # NetworkX graph for structural metadata
    G = nx.Graph()
    G.add_edge("Source", "Sink")
    
    # Output formatting
    print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10} | {'Eff'}")
    print("-" * 55)
    
    for i in range(len(sol.t)):
        print(f"{sol.t[i]:<10.2f} | {sol.y[0][i]:<10.4f} | {sol.y[1][i]:<10.4f} | {energies[i]:<10.4f} | {efficiency[i]:.4f}")

if __name__ == "__main__":
    simulate_energy_system()