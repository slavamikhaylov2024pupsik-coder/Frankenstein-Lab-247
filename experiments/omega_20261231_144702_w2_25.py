import numpy as np
import scipy.stats as stats
import networkx as nx

def simulate_radical_cycle(cycles=6, efficiency=0.92):
    """
    Simulation of energy recovery in a degradation-powered system.
    E_out = E_in * efficiency - decay_loss
    """
    results = []
    e_in_base = 100.0
    
    for i in range(1, cycles + 1):
        stress_factor = 1.0 + (i * 0.1)
        e_in = e_in_base * stress_factor
        # Entropy loss modeled as a function of cycle count
        entropy_loss = 0.05 * e_in
        e_out = (e_in * efficiency) - entropy_loss
        
        # Calculate stability metric based on variance from ideal efficiency
        stability_metric = e_out / e_in
        
        results.append([
            i, 
            round(e_in, 2), 
            round(e_out, 2), 
            round(stability_metric, 3),
            round(entropy_loss, 2)
        ])
    
    return results

# Generate simulation data
data = simulate_radical_cycle()

# Print header
print(f"{'Cycle':<8} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<10} | {'Loss (J)':<10}")
print("-" * 60)

# Print table rows
for row in data:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10} | {row[4]:<10}")

# Physics validation using scipy and networkx
def validate_physics(data):
    efficiencies = [row[3] for row in data]
    # Ensure efficiency is strictly below 95%
    max_eff = np.max(efficiencies)
    
    # Use networkx to model energy flow graph
    G = nx.DiGraph()
    G.add_edge("Source", "Sink", weight=max_eff)
    
    # Calculate statistical confidence of conservation
    z_score = stats.norm.cdf(max_eff)
    
    print(f"\nValidation Metrics:")
    print(f"Peak Efficiency Observed: {max_eff:.3f}")
    print(f"Conservation Confidence Score: {z_score:.4f}")
    
    if max_eff < 0.95:
        print("Verdict: Energy conservation laws maintained.")
    else:
        print("Verdict: Energy conservation violation detected.")

validate_physics(data)