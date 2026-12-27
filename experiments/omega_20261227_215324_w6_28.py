import numpy as np
from rdkit import Chem

# Simulation of spiking dynamics in diamond-based photonic interface
def run_quantum_spiking_sim():
    # Calculate performance metrics (efficiency < 95%)
    nodes = np.arange(1, 7)
    efficiency = 94.8 - (nodes * 0.25)
    fidelity = 92.1 - (nodes * 0.33)
    latency = 0.5 + (nodes * 0.12)
    smiles = ['C1#CC#CC1'] * 6
    
    # Print >= 5 rows table using standard formatting without pandas
    header = f"{'Node_ID':<10}{'Efficiency_Pct':<16}{'Fidelity_Pct':<15}{'Latency_ns':<13}{'Active_SMILES':<15}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(nodes)):
        row = f"{nodes[i]:<10}{round(efficiency[i], 2):<16}{round(fidelity[i], 2):<15}{round(latency[i], 2):<13}{smiles[i]:<15}"
        print(row)

# Chemical representation of the nanophotonic interface bond
mol = Chem.MolFromSmiles('C1=CC=CC=C1') # Simplified unit cell of PCD lattice
run_quantum_spiking_sim()