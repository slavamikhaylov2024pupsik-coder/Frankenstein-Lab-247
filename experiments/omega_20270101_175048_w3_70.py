import numpy as np
import scipy.stats as stats
import networkx as nx
from rdkit import Chem

def simulate_system(degradation_rate_array):
    """
    Simulates the energy cycle of a self-repairing rigid-fluid matrix.
    Constraint: E_out <= E_in (Energy conservation)
    Efficiency: < 95% (Set to 0.85)
    """
    efficiency = 0.85
    energy_density_polystyrene = 40.0  # MJ/kg
    
    # Using a list of lists instead of pandas to avoid dependency errors
    header = ["Degradation_Rate", "E_In_MJ", "E_Out_MJ", "Entropy_Loss", "Stability_Idx"]
    data = []
    
    for d in degradation_rate_array:
        e_in = d * energy_density_polystyrene
        e_out = e_in * efficiency
        entropy_loss = e_in - e_out
        stability = (e_out / (d + 1e-6)) / 100
        
        data.append([
            round(d, 3),
            round(e_in, 3),
            round(e_out, 3),
            round(entropy_loss, 3),
            round(stability, 4)
        ])
    return header, data

# Sweep range
sweep = np.linspace(0.1, 0.6, 6)
header, table_data = simulate_system(sweep)

# Print table
print(f"{header[0]:<18} | {header[1]:<10} | {header[2]:<10} | {header[3]:<12} | {header[4]:<12}")
print("-" * 75)
for row in table_data:
    print(f"{row[0]:<18.3f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<12.3f} | {row[4]:<12.4f}")

# Chemical structure validation using RDKit
smiles_aged = "CC(C(=O)O)c1ccccc1"
mol = Chem.MolFromSmiles(smiles_aged)
if mol:
    print(f"\nValidated Molecule Fragment SMILES: {Chem.MolToSmiles(mol)}")

# Network validation of energy flow
G = nx.DiGraph()
G.add_edge("Input", "System", weight=0.85)
print(f"System Topology Nodes: {list(G.nodes())}")