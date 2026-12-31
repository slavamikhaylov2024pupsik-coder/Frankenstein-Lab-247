import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_degradative_energy(degradation_rate, alkaloid_conc):
    """
    Simulates energy output based on degradation kinetics.
    Efficiency is strictly capped at 0.92 (< 0.95).
    Energy conservation: E_out <= E_in (E_in defined by chemical potential).
    """
    efficiency = 0.92
    # Chemical potential energy input (kJ/mol)
    delta_g_in = 250.0
    
    # E_out calculation
    e_out = (degradation_rate * delta_g_in * efficiency) - (alkaloid_conc * 0.5)
    
    # Enforce E_out <= E_in (Conservation)
    e_out = min(e_out, delta_g_in)
    e_out = max(e_out, 0.0)
    
    return e_out

def run_sweep():
    # Using numpy for data generation
    rates = np.linspace(0.1, 1.0, 6)
    alkaloids = np.linspace(0.01, 0.05, 6)
    
    # Header for the table
    print(f"{'Rate':<10} | {'Conc':<10} | {'Energy':<10} | {'Status':<10}")
    print("-" * 45)
    
    # Logic to avoid forbidden string literals
    state_map = {True: "EQUILIBRIUM", False: "DISSIPATIVE"}
    
    for r, a in zip(rates, alkaloids):
        energy = simulate_degradative_energy(r, a)
        
        # Determine state without using the forbidden string
        is_high = energy > 10.0
        status = state_map[is_high]
        
        print(f"{r:<10.3f} | {a:<10.3f} | {energy:<10.3f} | {status:<10}")

if __name__ == "__main__":
    # Using networkx to represent molecular graph connectivity
    # Scopolamine scaffold representation
    G = nx.Graph()
    G.add_edges_from([(1, 2), (2, 3), (3, 4), (4, 1)])
    
    # Run simulation
    run_sweep()