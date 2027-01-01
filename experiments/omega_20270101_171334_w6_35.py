import numpy as np
import scipy.stats as stats
import networkx as nx

# Physical constants and constraints
E_IN_MAX = 100.0  
EFFICIENCY = 0.85  # Must be < 0.95
DT = 0.1

def simulate_cycle(degradation_rate):
    """
    Model: E_out = E_in * EFFICIENCY - Loss_due_to_entropy
    Ensures E_out <= E_in * EFFICIENCY
    """
    energy_in = np.linspace(10, E_IN_MAX, 6)
    results = []
    
    for ein in energy_in:
        # Entropy loss modeled via scipy distribution
        entropy_loss = degradation_rate * stats.norm.cdf(0.5)
        e_out = (ein * EFFICIENCY) - entropy_loss
        
        # Structural state: 0 (Fluid) to 1 (Rigid)
        state_rigidity = np.clip((e_out / ein), 0, 1)
        
        results.append([
            round(ein, 2),
            round(e_out, 2),
            round(degradation_rate, 4),
            round(state_rigidity, 4)
        ])
    return results

# Generate sweep table
data = simulate_cycle(0.05)

# Print header
print(f"{'E_In':<10} | {'E_Out':<10} | {'Degradation':<12} | {'Rigidity':<10}")
print("-" * 50)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<12.4f} | {row[3]:<10.4f}")

# Network representation of molecular connectivity
G = nx.Graph()
G.add_edges_from([(0, 1), (1, 2), (2, 3)])
print(f"\nMolecular Graph Nodes: {G.number_of_nodes()}")

# SMILES representation
smiles_monomer = "CC(C(=O)OCC)=C.CC(O)C(=O)O"
print(f"Target Molecule SMILES: {smiles_monomer}")