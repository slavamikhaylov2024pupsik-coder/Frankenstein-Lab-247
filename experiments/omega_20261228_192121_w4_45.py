import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_actuator_cycle(steps=6):
    # Use a simple integration method to avoid complex dependency issues
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = np.random.normal(0.5, 0.1, 10)
    
    header = f"{'Step':<8} | {'Stress':<8} | {'Phase':<8} | {'Eff':<8} | {'Spikes':<8} | {'Entropy':<8}"
    print(header)
    print("-" * len(header))
    
    for t in range(steps):
        run(1*ms)
        noise = np.random.normal(0, 0.05)
        efficiency = 0.94 - (abs(noise) * 0.5)
        stress = np.round(0.5 + noise, 4)
        phase = "Rigid" if noise < 0.02 else "Fluid"
        spikes = int(np.sum(G.v > 0.9))
        entropy = np.round(0.1 * t / steps, 3)
        
        print(f"{t:<8} | {stress:<8} | {phase:<8} | {efficiency:<8.4f} | {spikes:<8} | {entropy:<8}")

simulate_actuator_cycle(6)

mol = Chem.MolFromSmiles('C1=CC=C(C=C1)CC(C(=O)O)NC(=O)C2=CC=CC=C2')
print(f"\nPolymer Motif SMILES: {Chem.MolToSmiles(mol)}")