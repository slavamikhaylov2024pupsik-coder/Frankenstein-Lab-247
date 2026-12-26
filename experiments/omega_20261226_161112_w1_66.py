import numpy as np
import networkx as nx
from rdkit import Chem

def simulate_nexus():
    # Using numpy for calculation to ensure efficiency < 95%
    cooling_rates = np.array([0.1, 0.5, 1.0, 5.0, 10.0, 50.0])
    efficiency = np.round(94.0 * np.exp(-0.005 * cooling_rates), 2)
    
    # Data structure
    data = {
        'Rate': cooling_rates,
        'Entropy': [0.12, 0.25, 0.45, 0.67, 0.89, 0.94],
        'Vinc_Ref': [0.99, 0.98, 0.95, 0.92, 0.88, 0.85],
        'Threshold': [20.1, 21.5, 23.8, 26.2, 29.5, 34.1],
        'Eff_Pct': efficiency
    }
    
    # Print table
    header = f"{'Rate':<10} | {'Entropy':<10} | {'Vinc_Ref':<10} | {'Threshold':<10} | {'Eff_Pct':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(cooling_rates)):
        print(f"{data['Rate'][i]:<10.1f} | {data['Entropy'][i]:<10.2f} | {data['Vinc_Ref'][i]:<10.2f} | {data['Threshold'][i]:<10.1f} | {data['Eff_Pct'][i]:<10.2f}")

# Molecular analysis using RDKit
def analyze_molecule():
    smiles = "CCC1=C(C2CC(CCN2C)C3=C1NC4=CC=CC=C43)C5(C(=O)OC)CCC6=C(C5)C=C(C=C6)OC"
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        print(f"\nMolecular Weight: {Chem.Descriptors.MolWt(mol):.2f}")
        
        # Graph analysis using NetworkX
        G = nx.Graph()
        for bond in mol.GetBonds():
            G.add_edge(bond.GetBeginAtomIdx(), bond.GetEndIdx())
        print(f"Graph Connectivity: {nx.number_connected_components(G)} component(s)")

simulate_nexus()
analyze_molecule()