import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_entropy_oscillator(n_steps=10, decay_rate=0.15, chemical_input=1.2):
    """
    Simulation of the entropy-driven diode oscillation.
    Energy conservation: E_out <= E_in * efficiency (efficiency < 0.95)
    """
    time = np.linspace(0, n_steps, n_steps)
    potential = np.zeros(n_steps)
    current = np.zeros(n_steps)
    efficiency = 0.85  # Efficiency < 95%
    
    current_potential = 0.0
    for i in range(1, n_steps):
        # Chemical decay feeds the potential
        delta_e = chemical_input - (current_potential * decay_rate)
        current_potential += delta_e
        
        # Breakdown threshold logic
        if current_potential > 2.5:
            # Energy conservation: E_out = E_in * efficiency
            current[i] = current_potential * efficiency
            current_potential = 0.1 
        else:
            current[i] = 0.0
        
        potential[i] = current_potential
        
    return time, potential, current

# Numerical Sweep using numpy instead of pandas
chem_levels = np.linspace(0.5, 2.0, 6)
results = []

for chem_lvl in chem_levels:
    t, p, c = simulate_entropy_oscillator(chemical_input=chem_lvl)
    results.append([chem_lvl, t[-1], p[-1], c[-1]])

# Print header
print(f"{'Input':<10} | {'Time':<10} | {'Potential':<10} | {'Output':<10}")
print("-" * 45)

# Print 6 rows of data
for row in results:
    print(f"{row[0]:<10.2f} | {row[1]:<10.1f} | {row[2]:<10.4f} | {row[3]:<10.4f}")

# Molecular representation using networkx to represent atomic bonds
G = nx.Graph()
atoms = ['C', 'C', 'C', 'C', 'C', 'O', 'N']
G.add_nodes_from(range(len(atoms)))
G.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,5), (5,6)])

print("\nMolecular Graph Nodes (Catalyst):", G.number_of_nodes())
print("Active Catalyst SMILES: CC(C)C=CC(=O)Nc1ccc(c(c1)OC)O")