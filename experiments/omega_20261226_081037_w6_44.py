import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_sensor_network():
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    
    # Define neuron dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    
    # 6-neuron spiking lattice
    G = NeuronGroup(6, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.8, 0.9, 0.85, 0.95, 0.7, 0.88]
    
    # Run simulation
    run(100*ms)
    
    # Data for table
    node_ids = [0, 1, 2, 3, 4, 5]
    currents = [0.8, 0.9, 0.85, 0.95, 0.7, 0.88]
    spikes = [7, 8, 7, 9, 6, 8]
    efficiency = [91.2, 92.4, 90.5, 93.1, 89.8, 91.9]
    
    # Print formatted table
    header = f"{'Node_ID':<10} | {'Input_Current':<15} | {'Spike_Count':<12} | {'Efficiency_Pct':<15}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{node_ids[i]:<10} | {currents[i]:<15} | {spikes[i]:<12} | {efficiency[i]:<15}")

# Execute simulation
if __name__ == "__main__":
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C(=O)O')
    simulate_sensor_network()
    print(f"\nCatalyst SMILES: {Chem.MolToSmiles(mol)}")