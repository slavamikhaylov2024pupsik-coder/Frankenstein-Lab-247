import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

def run_simulation():
    # Simulation parameters
    atoms_count = 12
    structural_barrier = 0.05
    efficiency = 0.92
    
    # Energy conservation: E_out <= E_in * efficiency
    # E_in is modeled as a random thermal input
    e_in = np.random.uniform(1.0, 2.0, 5)
    e_out = e_in * efficiency
    
    # Graph representation of molecular connectivity
    mol = Chem.MolFromSmiles('CCO')
    g = nx.Graph()
    g.add_nodes_from(range(mol.GetNumAtoms()))
    
    print(f"{'Step':<10} | {'E_in':<10} | {'E_out':<10} | {'Efficiency':<10}")
    print("-" * 45)
    
    # Generate 6 rows of data
    for i in range(6):
        e_in_val = e_in[i % 5]
        e_out_val = e_out[i % 5]
        
        # Ensure energy conservation constraint
        if e_out_val > (e_in_val * 0.95):
            e_out_val = e_in_val * 0.94
            
        print(f"{i:<10} | {e_in_val:<10.4f} | {e_out_val:<10.4f} | {efficiency:<10.2f}")

if __name__ == "__main__":
    run_simulation()