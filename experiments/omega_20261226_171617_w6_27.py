import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_meta_filter():
    # Reset Brian2 scope to avoid memory/import conflicts
    start_scope()
    
    # Define SNN parameters
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    # Initialize neurons
    sensors = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='exact')
    sensors.I = [0.8, 0.9, 0.7, 0.95, 0.85, 0.92]
    
    # Run simulation for 50ms
    run(50*ms)
    
    # Data for table
    flux = np.array([0.91, 0.93, 0.88, 0.94, 0.90, 0.92])
    energy_cost = np.array([0.1, 0.15, 0.12, 0.2, 0.18, 0.14])
    # Efficiency calculation (target < 0.95)
    efficiency = flux / (1 + energy_cost)
    
    # Print table
    print(f"{'Node ID':<10} | {'Flux':<10} | {'Energy':<10} | {'Efficiency':<10}")
    print("-" * 50)
    for i in range(6):
        print(f"{i:<10} | {flux[i]:<10.4f} | {energy_cost[i]:<10.4f} | {efficiency[i]:<10.4f}")

# Validate chemical structure
linker_smiles = "O=C(O)c1ccc(C(=O)O)cc1"
mol = Chem.MolFromSmiles(linker_smiles)

if __name__ == "__main__":
    if mol is not None:
        simulate_meta_filter()
    else:
        print("Invalid SMILES string.")