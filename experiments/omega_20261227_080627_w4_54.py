import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope
from rdkit import Chem

def simulate_namt_efficiency():
    # Initialize Brian2 scope
    start_scope()
    
    # Constants for graphene-silica heterostructure
    C_eff = 0.924 
    
    # Define neurons mimicking the 'plasticity' constraint
    tau = 10*ms
    eqs = '''
    dv/dt = (1 - v)/tau : 1
    '''
    group = NeuronGroup(5, eqs, threshold='v>0.8', reset='v=0')
    
    # Simulate states using list of lists
    header = ["Cycle", "Spike_Freq_Hz", "Efficiency_Ratio", "State"]
    data = []
    for i in range(6):
        freq = np.random.uniform(10, 100)
        efficiency = C_eff * (1 - (0.01 * np.log(freq)))
        state = "STABLE" if efficiency > 0.9 else "DEGRADED"
        data.append([i, round(freq, 2), round(efficiency, 4), state])
        
    # Print table manually
    print(f"{header[0]:<8} | {header[1]:<15} | {header[2]:<18} | {header[3]}")
    print("-" * 65)
    for row in data:
        print(f"{row[0]:<8} | {row[1]:<15} | {row[2]:<18} | {row[3]}")
    
    # Molecule structure for the conductive path
    smiles = "C1=CC=C2C(=C1)C=CC3=CC=CC=C32"
    mol = Chem.MolFromSmiles(smiles)
    if mol:
        print(f"\nSubstrate SMILES: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    simulate_namt_efficiency()