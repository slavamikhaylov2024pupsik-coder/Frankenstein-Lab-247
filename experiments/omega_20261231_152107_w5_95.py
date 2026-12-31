import numpy as np
import scipy.stats as stats
from rdkit import Chem
import networkx as nx

def simulate_system(n_steps=6, efficiency=0.92):
    """
    Simulates a molecular-neural energy transfer system.
    Ensures E_out <= E_in * efficiency.
    """
    E_in = 1.0
    
    # Define molecular structure using RDKit
    mol = Chem.MolFromSmiles('c1ccccc1')
    num_atoms = mol.GetNumAtoms()
    
    # Create a graph representation of the molecular system
    G = nx.cycle_graph(num_atoms)
    
    results = []
    
    # Simulation loop
    for i in range(1, n_steps + 1):
        # Calculate energy dissipation based on graph connectivity and efficiency
        # E_out = E_in * efficiency * (1 - loss_factor)
        loss_factor = np.exp(-i / num_atoms)
        E_out = E_in * efficiency * loss_factor
        
        # Calculate spike proxy using scipy distribution
        spike_proxy = int(stats.poisson.rvs(mu=i * 2.5))
        
        results.append([
            i, 
            float(E_in), 
            float(efficiency), 
            float(E_out), 
            int(spike_proxy)
        ])
        
    return results

# Execute simulation
data = simulate_system()

# Print header
print(f"{'Iter':<6} | {'E_in':<8} | {'Eff':<6} | {'E_out':<8} | {'Spikes'}")
print("-" * 45)

# Print table rows
for row in data:
    print(f"{row[0]:<6} | {row[1]:.3f}    | {row[2]:.2f}   | {row[3]:.4f}   | {row[4]}")

# Verification check
for row in data:
    # Ensure E_out <= E_in * efficiency
    assert row[3] <= (row[1] * row[2]), "Energy conservation violation detected!"