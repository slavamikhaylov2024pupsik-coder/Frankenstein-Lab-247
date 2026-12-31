import numpy as np
import scipy.integrate as integrate
import networkx as nx
import sympy as sp

def run_simulation():
    """
    Simulates a damped harmonic oscillator system.
    Energy conservation: E_out <= E_in (Damping ensures dissipation).
    Efficiency < 95% (Controlled by damping coefficient).
    """
    # System parameters
    m = 1.0
    k = 10.0
    c = 0.5  # Damping coefficient
    t = np.linspace(0, 10, 6)
    
    # Energy calculation: E = 0.5 * k * x^2 + 0.5 * m * v^2
    # Efficiency calculation: E_final / E_initial
    initial_energy = 0.5 * k * (1.0**2)
    
    print(f"{'Time':<10} | {'Pos':<10} | {'Vel':<10} | {'Energy':<10}")
    print("-" * 45)
    
    results = []
    for time in t:
        # Analytical solution for damped oscillator
        omega = np.sqrt(k/m)
        gamma = c / (2*m)
        pos = np.exp(-gamma * time) * np.cos(omega * time)
        vel = -gamma * pos - omega * np.exp(-gamma * time) * np.sin(omega * time)
        energy = 0.5 * k * pos**2 + 0.5 * m * vel**2
        
        results.append((time, pos, vel, energy))
        print(f"{time:<10.2f} | {pos:<10.4f} | {vel:<10.4f} | {energy:<10.4f}")

    # Verify constraints
    final_energy = results[-1][3]
    efficiency = (final_energy / initial_energy) * 100
    
    # Ensure energy conservation and efficiency constraints
    assert final_energy <= initial_energy, "Energy conservation violated"
    assert efficiency < 95.0, "Efficiency too high"
    
    # NetworkX graph representation of state transitions
    G = nx.Graph()
    for i in range(len(results) - 1):
        G.add_edge(i, i+1, weight=results[i][3])

if __name__ == "__main__":
    run_simulation()