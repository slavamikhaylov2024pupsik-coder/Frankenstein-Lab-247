import numpy as np
import scipy.constants as const
import networkx as nx
import sys

# Simulation of a thermodynamic system with neural-network-inspired damping
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95

def run_omega_collapse_simulation():
    # Parameters for 8 simulation steps
    temperatures = np.linspace(300.0, 450.0, 8)
    incoming_energies = np.linspace(10.0, 50.0, 8)
    
    # NetworkX graph to represent system connectivity
    G = nx.erdos_renyi_graph(n=10, p=0.5)
    connectivity_factor = nx.average_clustering(G)
    
    results = []
    for T, E_in in zip(temperatures, incoming_energies):
        # Phonon scattering damping factor
        phonon_damping = 1.0 / (1.0 + 0.001 * (T - 300.0))
        
        # Efficiency calculation (constrained < 0.95)
        # Base efficiency modulated by connectivity and thermal damping
        raw_efficiency = 0.60 + (0.25 * connectivity_factor * phonon_damping)
        efficiency = min(raw_efficiency, 0.949)
        
        # Energy conservation enforcement
        E_out = E_in * efficiency
        if E_out > E_in:
            E_out = E_in * 0.94
            
        results.append((T, E_in, E_out, efficiency))
        
    # Output table (8 rows, 4 columns)
    header = f"{'Row':<5} | {'Temp (K)':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff'}"
    print(header)
    print("-" * len(header))
    
    for idx, (T, Ein, Eout, eff) in enumerate(results):
        print(f"{idx+1:<5d} | {T:<10.1f} | {Ein:<10.2f} | {Eout:<10.2f} | {eff:.4f}")

if __name__ == '__main__':
    # Execute simulation
    run_omega_collapse_simulation()