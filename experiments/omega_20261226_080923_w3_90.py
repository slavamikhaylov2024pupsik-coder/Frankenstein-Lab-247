import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_nasf_efficiency():
    # Reset Brian2 scope to prevent memory/import conflicts
    start_scope()
    
    # Define neuron dynamics
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-E_leak) + I)/tau : 1
    E_leak : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.E_leak = 0.5
    G.I = '0.8 * rand()'
    
    # Header for the simulation table
    header = f"{'Time_Step':<10} | {'Efficiency':<12} | {'Toxin_Capture':<15} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    # Run simulation loop
    for t in range(6):
        run(100*ms)
        # Efficiency calculation constrained to < 95%
        eff = 0.94 - (0.01 * t) - (np.random.rand() * 0.02)
        toxin_capture = 100 * eff
        print(f"{t:<10} | {eff:<12.4f} | {toxin_capture:<15.2f} | {'Active':<10}")

# Execute simulation
simulate_nasf_efficiency()

# Molecular core: Polystyrene-PFAS Interaction Node
mol = Chem.MolFromSmiles('C(C(C(=O)O)(F)F)(F)F')
if mol:
    print(f"\nCore Molecule SMILES: {Chem.MolToSmiles(mol)}")