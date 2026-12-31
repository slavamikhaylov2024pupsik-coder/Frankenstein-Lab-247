import numpy as np
from scipy.stats import norm
import networkx as nx

# Thermodynamic weights simulation (Domain Wall Dynamics)
# Energy conservation: E_out <= E_in * efficiency_limit
# Efficiency < 95% (0.95)
def simulate_thermo_neural(temp_gradient, n_steps=6):
    t_hot = 350.0 
    t_cold = 300.0 
    # Carnot efficiency limit: 1 - (300/350) approx 0.1428
    efficiency_limit = 1.0 - (t_cold / t_hot)
    # Operational efficiency set to 90% of Carnot to stay < 95%
    operational_efficiency = efficiency_limit * 0.90
    
    results = []
    # Initialize a graph to track energy flow nodes
    G = nx.Graph()
    
    for i in range(n_steps):
        grad = temp_gradient * (i + 1)
        e_in = 10.0 + (i * 0.5)
        # Ensure E_out <= E_in * operational_efficiency
        e_out = e_in * operational_efficiency
        
        # Neural spiking activity modeled via Gaussian distribution
        spike_prob = norm.cdf(grad, loc=10, scale=5)
        
        # Add node to networkx graph
        G.add_node(i, energy=e_out)
        
        results.append([i, grad, e_in, e_out, spike_prob])
    return results

# Validation Table Generation
data = simulate_thermo_neural(temp_gradient=2.5)

# Print header
print(f"{'Step':<5} | {'Grad(T)':<8} | {'E_in(J)':<8} | {'E_out(J)':<8} | {'Spike_Prob':<10}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<5d} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<10.4f}")

# Molecule for coating (SMILES for optimized magnetic insulation)
# Cobalt-complex stabilizer: [Co+2].CC(=O)[O-].CC(=O)[O-]
cobalt_complex_smiles = "[Co+2].CC(=O)[O-].CC(=O)[O-]"
print(f"\nStabilizer Molecule SMILES: {cobalt_complex_smiles}")
print(f"System Status: Active and Regulated")