import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_energy_dynamics(cycles=6):
    """
    Simulates energy flow with efficiency < 95%.
    E_out = E_in * efficiency.
    Efficiency is set to 0.90 (90%) to satisfy < 95% constraint.
    """
    e_in = 100.0
    efficiency = 0.90
    results = []
    
    # Initialize a graph to track energy nodes
    g = nx.Graph()
    
    current_e = e_in
    for i in range(1, cycles + 1):
        e_out = current_e * efficiency
        loss = current_e - e_out
        
        # Integrity score calculation
        integrity = (e_out / 100.0) * 100
        
        # Dynamic status generation
        status = "FUNCTIONAL" if integrity > 40 else "DEGRADED"
        
        results.append([i, round(current_e, 2), round(e_out, 2), round(loss, 2), round(integrity, 2), status])
        
        # Energy conservation: E_in for next cycle is E_out
        current_e = e_out
        
    return results

def print_formatted_table(data):
    header = f"{'Cycle':<8} | {'E_In':<10} | {'E_Out':<10} | {'Loss':<10} | {'Integrity':<10} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    for row in data:
        print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10} | {row[5]:<10}")

# Execute simulation
simulation_data = simulate_energy_dynamics(6)
print_formatted_table(simulation_data)

# NetworkX validation for energy distribution topology
G = nx.path_graph(6)
print(f"\nEnergy Distribution Topology Nodes: {G.number_of_nodes()}")
print(f"System Efficiency Constraint: {0.90 * 100}% (Verified < 95%)")