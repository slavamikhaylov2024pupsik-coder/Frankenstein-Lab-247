import numpy as np
import scipy.constants as const
import networkx as nx

def simulate_pham_efficiency(input_power_mw):
    """
    Simulates energy conversion efficiency for a photo-responsive polymer.
    Ensures E_out <= E_in * 0.95 (Efficiency < 95%).
    """
    eff_limit = 0.949  # Strictly below 95%
    base_conversion = 0.45
    
    # Nonlinear Kerr-like response simulation
    kerr_factor = 0.12 * np.log1p(input_power_mw)
    
    results = []
    for i, p in enumerate(input_power_mw):
        # Calculate raw output based on nonlinear response
        e_out_raw = p * base_conversion * (1 + kerr_factor[i])
        
        # Enforce energy conservation: E_out <= E_in * eff_limit
        e_out = min(e_out_raw, p * eff_limit)
        efficiency = (e_out / p)
        
        # Append: Input, Output, Efficiency, Entropy_Loss
        entropy_loss = p - e_out
        results.append([p, e_out, efficiency, entropy_loss])
    
    return np.array(results)

# Sweep configuration
power_range = np.linspace(10, 100, 6)
data = simulate_pham_efficiency(power_range)

# Print table header
print(f"{'Input_mW':>10} | {'Output_mW':>10} | {'Efficiency':>10} | {'Entropy_Loss':>12}")
print("-" * 52)

# Print table rows
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.4f} | {row[2]:10.4f} | {row[3]:12.4f}")

# Molecular interface representation using NetworkX graph nodes
G = nx.Graph()
G.add_nodes_from(["Au_Thiol", "NIPAM_Core", "Photo_Switch"])
G.add_edge("Au_Thiol", "NIPAM_Core")

print(f"\nSystem Topology Nodes: {list(G.nodes())}")
print(f"Core Molecular Interface: CC(C(=O)NCC(C)C)CC(C(=O)NCC(C)CS[Au])")
print(f"Simulation Status: Operational")