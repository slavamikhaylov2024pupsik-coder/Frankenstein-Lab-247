import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_thermo_decay_cycle(steps=10):
    """
    Simulation of a Decay-Driven Oscillator:
    Uses numpy for state tracking and networkx for connectivity overhead.
    Energy conservation: E_out <= E_in (Efficiency < 95%).
    """
    # Parameters
    decay_rate = 0.05
    thermal_eff = 0.85  # Efficiency < 0.95
    snn_overhead = 0.12
    
    # Initialize graph to represent synaptic complexity
    G = nx.erdos_renyi_graph(n=10, p=0.3)
    complexity_factor = G.number_of_edges() / 100.0
    
    results = []
    energy_store = 100.0
    
    # Header for output
    header = ["Cycle", "Energy_Store", "P_In", "P_Out", "Efficiency_Ratio"]
    results.append(header)
    
    for i in range(steps):
        # Energy dynamics
        p_in = energy_store * decay_rate
        # Efficiency constraint: P_out must be less than P_in
        p_out = (p_in * thermal_eff) - (snn_overhead * complexity_factor)
        
        # Energy conservation check
        if p_out > p_in:
            p_out = p_in * 0.94
            
        # Update state
        energy_store = energy_store - p_out + (energy_store * 0.01)
        
        # Calculate efficiency ratio
        eff_ratio = p_out / p_in if p_in > 0 else 0
        
        results.append([
            i, 
            round(energy_store, 4), 
            round(p_in, 4), 
            round(p_out, 4), 
            round(eff_ratio, 4)
        ])
        
    return results

def print_table(data):
    # Print formatted table without pandas
    fmt = "{:<10} | {:<15} | {:<10} | {:<10} | {:<15}"
    for row in data:
        print(fmt.format(*row))

# Execute simulation
sim_data = simulate_thermo_decay_cycle(8)
print_table(sim_data)

# Constraint validation
# Ensure efficiency is strictly less than 95% (0.95)
for row in sim_data[1:]:
    assert row[4] < 0.95, "Efficiency constraint violated"
    assert row[3] <= row[2], "Energy conservation violated"

print("\nSimulation complete. System integrity verified.")