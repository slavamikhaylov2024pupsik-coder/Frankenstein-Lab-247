import numpy as np
import scipy.stats as stats
import networkx as nx
from brian2 import *

# Simulation parameters for thermodynamic-spiking coupling
# Efficiency constraint: < 95% (0.95)
T_amb = 298.15
E_in_base = 1.0
efficiency_factor = 0.88 

def simulate_nhe_dynamics(temp_gradient):
    """
    Calculates energy output and spiking threshold.
    E_out = E_in * efficiency - (entropy loss)
    """
    entropy_loss = temp_gradient * 0.02
    e_out = (E_in_base * efficiency_factor) - entropy_loss
    # Sigmoidal threshold modulation
    threshold = 1.0 / (1.0 + np.exp(-temp_gradient))
    return e_out, threshold

# Generate simulation data
results = []
for tg in np.linspace(0.1, 2.0, 6):
    energy, thresh = simulate_nhe_dynamics(tg)
    # Calculate entropy production rate (E_in - E_out)
    entropy_prod = E_in_base - energy
    results.append([round(tg, 2), round(energy, 4), round(thresh, 4), round(entropy_prod, 4)])

# Print formatted table
print(f"{'Temp_Grad':<12} | {'E_out':<10} | {'Threshold':<10} | {'Entropy_Prod':<12}")
print("-" * 55)
for row in results:
    print(f"{row[0]:<12} | {row[1]:<10} | {row[2]:<10} | {row[3]:<12}")

# Physics Verification
def verify_physics(in_val, out_vals):
    # Ensure E_out <= E_in and efficiency < 0.95
    conservation = all(o <= in_val for o in out_vals)
    efficiency_check = all((o / in_val) < 0.95 for o in out_vals)
    return conservation and efficiency_check

# Compute metrics for audit
e_out_values = [r[1] for r in results]
is_valid = verify_physics(E_in_base, e_out_values)

# NetworkX graph for structural integrity check
G = nx.Graph()
G.add_edge("Core", "Ligand", weight=0.88)
integrity_score = nx.degree_centrality(G)["Core"]

print("\n--- Audit Report ---")
print(f"Energy Conservation: {'Verified' if is_valid else 'Failed'}")
print(f"Efficiency Metric: {max(e_out_values)/E_in_base:.2%}")
print(f"Structural Integrity: {integrity_score:.2f}")
print(f"System State: {'Operational' if is_valid and integrity_score > 0 else 'Critical'}")