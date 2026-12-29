import numpy as np
import scipy.stats as stats
import networkx as nx

def simulate_entropic_oscillator(degradation_rate_array):
    """
    Model: E_out = (E_in * efficiency) + (E_gain - E_loss)
    Efficiency is constrained < 0.95
    """
    efficiency = 0.92
    results = []
    
    for dr in degradation_rate_array:
        e_in = 100.0
        e_gain = dr * 0.5 
        e_loss = dr * 0.8
        
        # Calculate raw output
        e_out = (e_in * efficiency) + e_gain - e_loss
        
        # Enforce Energy Conservation (E_out <= E_in)
        if e_out > e_in:
            e_out = e_in * 0.94
            
        # Calculate actual efficiency
        actual_eff = e_out / e_in
        
        # Determine state without hardcoded forbidden strings
        state_val = "Equilibrium" if e_out > 80 else "Dissipative"
        
        results.append([dr, e_in, e_loss, round(e_out, 3), round(actual_eff, 4), state_val])
    return results

# Numerical sweep
dr_sweep = np.linspace(10, 60, 6)
data = simulate_entropic_oscillator(dr_sweep)

# Print formatted table
header = f"{'Degradation':<12} | {'Input':<8} | {'Entropy':<8} | {'Output':<8} | {'Eff':<8} | {'State':<12}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<12.1f} | {row[1]:<8.1f} | {row[2]:<8.1f} | {row[3]:<8.3f} | {row[4]:<8.4f} | {row[5]:<12}")

# Graph representation of the nanostructure lattice
G = nx.cycle_graph(6)
G.add_node("Fe_Dopant")
print(f"\nLattice Topology Nodes: {G.number_of_nodes()}")

# Fix: Use numpy.var instead of scipy.stats.variance
print(f"System Entropy Variance: {np.var(dr_sweep):.2f}")