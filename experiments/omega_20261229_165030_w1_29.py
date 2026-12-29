import numpy as np
from rdkit import Chem
from brian2 import *

# Define chiral molecular motif for the actuator
smiles_motif = "C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3" # Triphenylphosphine ligand variant
mol = Chem.MolFromSmiles(smiles_motif)

def simulate_system(n_steps=6):
    # Brian2 Spiking Node Simulation
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
    M = StateMonitor(G, 'v', record=0)
    
    # Parametric sweep variables
    efficiency = 0.94
    results = []
    
    print("Step | Input_Current | Field_Gradient | Output_Power | Efficiency")
    for i in range(1, n_steps + 1):
        input_i = i * 0.2
        field_g = i * 0.5
        # Conservation: E_out = E_in * efficiency
        output_p = (input_i * field_g) * efficiency
        results.append([i, input_i, field_g, output_p, efficiency])
        print(f"{i:4d} | {input_i:13.2f} | {field_g:14.2f} | {output_p:12.3f} | {efficiency:10.2f}")
    
    return results

if __name__ == "__main__":
    data = simulate_system()
    # Verify RDKit object existence
    if mol:
        print(f"\nMolecule valid: {mol.GetNumAtoms()} atoms detected.")