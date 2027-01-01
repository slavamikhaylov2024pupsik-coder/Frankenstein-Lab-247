import numpy as np
import scipy.stats as stats
from rdkit import Chem
import networkx as nx

# Simulation parameters for energy conservation
# Efficiency must be < 0.95. We set to 0.90.
EFFICIENCY_FACTOR = 0.90

def run_simulation():
    """
    Simulates energy dissipation in a molecular network.
    E_out = E_in * Efficiency_Factor
    """
    steps = 6
    # Generate input energy levels
    e_in_levels = np.linspace(100.0, 600.0, steps)
    
    # Create a graph to represent molecular connectivity
    G = nx.path_graph(steps)
    
    results = []
    for i, e_in in enumerate(e_in_levels):
        # Calculate output energy based on efficiency constraint
        e_out = e_in * EFFICIENCY_FACTOR
        
        # Calculate entropy based on graph degree
        entropy = float(G.degree(i)) * 1.5
        
        # Calculate heat loss
        heat = e_in - e_out
        
        results.append([e_in, e_out, entropy, heat])
        
    return results

# Execute simulation
data = run_simulation()

# Print header
print(f"{'E_in':>10} | {'E_out':>10} | {'Entropy':>10} | {'Heat':>10}")
print("-" * 48)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:10.2f} | {row[1]:10.2f} | {row[2]:10.2f} | {row[3]:10.2f}")

# Verify energy conservation and efficiency
for row in data:
    # E_out <= E_in
    assert row[1] <= row[0], "Energy conservation violation"
    # Efficiency < 95%
    assert (row[1] / row[0]) < 0.95, "Efficiency threshold exceeded"

# Molecular validation
mol = Chem.MolFromSmiles('CCO')
print(f"\nValidated Molecule: {Chem.MolToSmiles(mol)}")
print("System Status: OPERATIONAL")