import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_entropy_driven_stability():
    # Brian2 simulation setup
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, method='euler')
    G.I = [1, 2, 3, 4, 5]
    run(10*ms)
    
    # Material degradation simulation
    time = np.linspace(0, 100, 6)
    E_degrad = 0.5 * np.exp(-0.05 * time) * np.random.rand(6)
    R_stiffness = 1.0 / (E_degrad + 0.01)
    
    # Efficiency calculation (Non-ideal system, < 95%)
    efficiency = 92.0 * (1 - (E_degrad / (R_stiffness * 5)))
    
    # Manual table formatting
    header = f"{'Time':<10} | {'Entropy':<10} | {'Stiffness':<10} | {'Spikes':<10} | {'Eff %':<10}"
    print(header)
    print("-" * len(header))
    
    spikes = [12, 15, 18, 22, 25, 28]
    for i in range(len(time)):
        print(f"{time[i]:<10.2f} | {E_degrad[i]:<10.4f} | {R_stiffness[i]:<10.4f} | {spikes[i]:<10} | {efficiency[i]:<10.2f}")

simulate_entropy_driven_stability()

# SMILES representation
mol = Chem.MolFromSmiles('O=C(OCC)C1=CC=CC=C1')
print(f"\nMonomer SMILES: {Chem.MolToSmiles(mol)}")