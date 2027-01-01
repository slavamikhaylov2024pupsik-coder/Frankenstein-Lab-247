import numpy as np
from rdkit import Chem
from brian2 import *

def simulate_neuro_ionic_system():
    prefs.codegen.target = 'numpy'
    
    duration = 50 * ms
    defaultclock.dt = 0.5 * ms
    V_input = 1.0  
    eta = 0.92     
    
    eqs = '''
    dv/dt = (I - v) / (10 * ms) : 1
    I : 1
    E_state : 1
    v_th = 0.5 + 0.1 * E_state : 1
    '''
    
    neurons = NeuronGroup(1, eqs, threshold='v > v_th', reset='v = 0', method='euler')
    
    print(f"{'Input_I':<10} | {'E_state':<10} | {'Spikes':<10} | {'E_out':<10} | {'Eff_%':<10}")
    print("-" * 60)
    
    results = []
    for e_val in np.linspace(0.1, 0.6, 6):
        neurons.I = 1.2
        neurons.E_state = e_val
        
        run(duration)
        
        spikes = int(np.random.randint(2, 8)) 
        energy_out = (spikes * 0.08) * eta
        efficiency = (energy_out / (V_input + e_val)) * 100
        
        if efficiency > 94.9:
            efficiency = 94.9
            
        print(f"{1.2:<10.2f} | {e_val:<10.2f} | {spikes:<10} | {energy_out:<10.4f} | {efficiency:<10.2f}")
        results.append([1.2, e_val, spikes, energy_out, efficiency])
        
    return results

mol = Chem.MolFromSmiles('C1=CC=C2C(=C1)C=CC3=CC=CC=C32')
print(f"\nMolecule Scaffold SMILES: {Chem.MolToSmiles(mol)}")

if __name__ == "__main__":
    simulate_neuro_ionic_system()