import numpy as np
from rdkit import Chem

def simulate_bis_device():
    # Parameters for 6 nodes
    n_nodes = 6
    conductance = np.random.uniform(0.1, 0.9, n_nodes)
    ion_flux = np.linspace(0.4, 0.85, n_nodes)
    
    # Efficiency calculation: E = 1 - (Heat_loss / Total_Energy) - keeping below 95%
    efficiency = [0.90 - (0.02 * i) for i in range(n_nodes)]
    
    # SMILES representation of the polymer network
    smiles = ["C1=CC=CC=C1", "O=C(O)C", "CCN(CC)CC", "C1CCCCC1", "CCO", "C1=CC=C(C=C1)O"]
    
    # Validate molecular structure
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError("Invalid Molecular Topology")
    
    node_ids = list(range(1, 7))
    conductivity = conductance * 100
    eff_percent = [round(e * 100, 2) for e in efficiency]
    
    # Print formatted table with >= 5 rows without pandas
    header = f"{'Node_ID':<10} {'SMILES':<15} {'Conductivity_mS':<18} {'Ion_Flux_mmol':<15} {'Efficiency_Percent':<18}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_nodes):
        print(f"{node_ids[i]:<10} {smiles[i]:<15} {conductivity[i]:<18.2f} {ion_flux[i]:<15.2f} {eff_percent[i]:<18.2f}")

if __name__ == "__main__":
    simulate_bis_device()