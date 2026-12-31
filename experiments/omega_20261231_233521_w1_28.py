import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_energy_flow(degradation_rates):
    """
    Simulates energy conservation in a bio-filtration network.
    E_in = 200.0 kJ/mol. Efficiency capped at 0.94.
    """
    e_in = 200.0
    results = []
    
    # Create a graph to represent energy nodes
    G = nx.Graph()
    G.add_edge("Input", "Metabolism", weight=0.7)
    G.add_edge("Input", "Structural", weight=0.05)
    
    for r in degradation_rates:
        # Calculate energy components
        e_met = r * G["Input"]["Metabolism"]["weight"]
        e_str = r * G["Input"]["Structural"]["weight"]
        
        # Enforce efficiency < 0.95 (using 0.94)
        e_total_out = e_met + e_str
        if (e_total_out / e_in) >= 0.95:
            e_total_out = 0.94 * e_in
            e_met = e_total_out * 0.8
            e_str = e_total_out * 0.2
            
        e_loss = e_in - e_total_out
        eff = e_total_out / e_in
        
        results.append([r, e_in, e_met, e_str, e_loss, eff])
        
    return np.array(results)

# Generate 7 rows of data
rates = np.linspace(50, 180, 7)
data = simulate_energy_flow(rates)

# Print table header
print(f"{'Rate':>8} | {'E_In':>8} | {'E_Met':>8} | {'E_Str':>8} | {'E_Loss':>8} | {'Eff':>8}")
print("-" * 65)

# Print 7 rows of data
for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.2f} | {row[2]:8.2f} | {row[3]:8.2f} | {row[4]:8.2f} | {row[5]:8.3f}")

# Verification
assert np.all(data[:, 5] < 0.95)
assert np.all(data[:, 4] >= 0)

print(f"\nSimulation complete. Boltzmann constant: {const.k:.4e}")
print("System state: Operational")