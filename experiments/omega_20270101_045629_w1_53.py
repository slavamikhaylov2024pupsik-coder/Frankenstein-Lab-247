import numpy as np
import brian2 as b2
from rdkit import Chem

# SMILES for the metabolic signaling molecule (Nitric Oxide donor base)
mol_smiles = "N=O" 
mol = Chem.MolFromSmiles(mol_smiles)

def simulate_neuro_feedback(n_steps=10):
    # Energy Conservation: E_out <= E_in (Conversion efficiency 85%)
    efficiency = 0.85
    
    # Brian2 Spiking Neuron Setup
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    tau : second
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.tau = 10 * b2.ms
    
    results = []
    e_in = 100.0 # Arbitrary energy units
    
    for i in range(n_steps):
        I_input = np.random.normal(1.5, 0.2)
        G.I = I_input
        b2.run(10 * b2.ms)
        
        e_out = (I_input * efficiency)
        results.append([i, I_input, G.v[0], e_out])
        
    return results

print("Step | Input_I | Membrane_V | E_out")
print("-" * 35)
for row in simulate_neuro_feedback():
    print(f"{int(row[0]):4d} | {row[1]:7.3f} | {row[2]:10.3f} | {row[3]:5.3f}")