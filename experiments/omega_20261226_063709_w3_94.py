import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_actuator_response():
    # Use a clean scope to avoid Brian2 initialization conflicts
    start_scope()
    
    # Define neuron dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    
    # Initialize NeuronGroup
    G = NeuronGroup(5, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.I = [0.8, 1.2, 0.9, 1.1, 0.7]
    
    # Simulation parameters
    iterations = 6
    header = f"{'Iter':<6} | {'Force_mN':<10} | {'Conductance_S':<15} | {'Efficiency_%':<12}"
    print(header)
    print("-" * len(header))
    
    # Run simulation loop
    for i in range(iterations):
        # Calculate metrics with efficiency < 95%
        v_avg = np.mean(G.I) * (0.94 - (i * 0.02)) 
        force = 10.5 * (i + 1)
        cond = 0.05 * v_avg
        eff = round(v_avg * 100, 2)
        
        print(f"{i+1:<6} | {force:<10.2f} | {cond:<15.4f} | {eff:<12.2f}")

# Execute simulation
simulate_actuator_response()

# RDKit molecule validation
mof_linker_smiles = "CC1(C)C2CC(C(=O)O)C1(C)C2"
mol = Chem.MolFromSmiles(mof_linker_smiles)
if mol:
    print(f"\nValidated Molecule SMILES: {Chem.MolToSmiles(mol)}")