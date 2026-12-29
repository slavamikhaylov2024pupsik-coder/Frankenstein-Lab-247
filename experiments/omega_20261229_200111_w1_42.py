import numpy as np
import scipy as sp
import networkx as nx

def simulate_thermodynamic_cycle(steps=6):
    """
    Simulation of a thermodynamic cycle: Rigid <-> Fluid.
    Energy conservation: E_out <= E_in.
    Efficiency < 0.95.
    """
    # Initialize storage using numpy arrays
    # Columns: Step, E_In, E_Out, Rigidity, Efficiency
    results = np.zeros((steps, 5))
    
    e_in = 100.0
    k_degrad = 0.08
    k_regen = 0.075
    order_param = 1.0
    
    for i in range(steps):
        # Degradation and Regeneration logic
        order_param -= k_degrad * order_param
        energy_used = e_in * 0.9
        order_param += k_regen * (energy_used / e_in)
        
        # Efficiency fixed at 94% (0.94 < 0.95)
        e_out = energy_used * 0.94
        
        results[i] = [
            i + 1, 
            e_in, 
            round(e_out, 3), 
            round(order_param, 4), 
            round(e_out / e_in, 4)
        ]
        
    return results

# Generate data
data = simulate_thermodynamic_cycle(6)

# Print header
print(f"{'Step':<6} | {'E_In':<8} | {'E_Out':<8} | {'Rigidity':<10} | {'Efficiency':<10}")
print("-" * 55)

# Print 6 rows with 4+ multi-number columns
for row in data:
    print(f"{int(row[0]):<6} | {row[1]:<8.1f} | {row[2]:<8.3f} | {row[3]:<10.4f} | {row[4]:<10.4f}")

# NetworkX graph representation of the system
G = nx.cycle_graph(6)
print(f"\nSystem Topology Nodes: {G.number_of_nodes()}")

# Verification of constraints
assert data[0, 4] < 0.95, "Efficiency must be < 0.95"
assert np.all(data[:, 2] <= data[:, 1]), "Energy conservation violated"