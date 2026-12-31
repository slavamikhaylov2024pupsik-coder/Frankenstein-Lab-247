import numpy as np
import scipy.stats as stats
import networkx as nx
from rdkit import Chem

# Constants for physics validation
DEGRADATION_RATE = 0.05
REGENERATION_EFF = 0.85  # Efficiency < 95%
TIME_STEPS = 6

def simulate_entropic_oscillator():
    """
    Simulates the energy flux of a memristive filament.
    Energy Conservation: E_out <= E_in
    """
    params = np.linspace(0.1, 0.6, TIME_STEPS)
    results = []
    
    for p in params:
        e_in = 100.0
        # Energy loss via entropy and degradation
        e_loss = e_in * DEGRADATION_RATE
        # Usable energy (E_out) must be <= E_in
        e_out = (e_in - e_loss) * REGENERATION_EFF
        
        # Index of equilibrium
        equilibrium = REGENERATION_EFF / (1.0 + DEGRADATION_RATE)
        
        results.append([p, e_in, e_loss, e_out, equilibrium])
        
    return np.array(results)

# Execute simulation
data = simulate_entropic_oscillator()

# Print header
print(f"{'Flux':<10} | {'E_in':<10} | {'Degradation':<12} | {'E_out':<10} | {'Equilibrium':<10}")
print("-" * 65)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.1f} | {row[2]:<12.1f} | {row[3]:<10.1f} | {row[4]:<10.2f}")

# Molecule representation using RDKit
mol = Chem.MolFromSmiles("[Ti+4].[O-2].[O-2]")
print(f"\nChemical System: {Chem.MolToSmiles(mol)}")

# Network representation using NetworkX
G = nx.Graph()
G.add_edge("Ti", "O")
print(f"System Topology Nodes: {list(G.nodes())}")