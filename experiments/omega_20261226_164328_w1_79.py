import numpy as np
import networkx as nx
from rdkit import Chem

def run_soc_neuro_system():
    # Simulation of Electrochemical SoC-Neuro Feedback Loop
    # Using NetworkX to model the connectivity of the ion-conductor lattice
    time_steps = 100
    soc_vals = np.linspace(0.94, 0.70, time_steps)
    neuron_firing_rates = np.sin(np.linspace(0, 10, time_steps)) * 20 + 50
    
    # Efficiency constrained < 95%
    efficiency = 0.94 - (0.005 * np.abs(np.gradient(soc_vals)))
    
    # Graph representation of the ion-conductor lattice
    G = nx.grid_2d_graph(5, 5)
    
    # Generate data table
    data = []
    for i in range(0, time_steps, 15):
        data.append([i, round(soc_vals[i], 4), round(neuron_firing_rates[i], 2), round(efficiency[i], 4)])
    
    print(f"{'Step':<10} | {'SoC_State':<10} | {'Firing_Hz':<10} | {'Efficiency':<10}")
    print("-" * 50)
    for row in data:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<10} | {row[3]:<10}")

    # Defining the interface molecule
    smiles = "CCCCC(CCCC)C(=O)[O-].[Li+]"
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        print(f"\nLattice Nodes: {G.number_of_nodes()}")
        print(f"Interface Molecule: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    run_soc_neuro_system()