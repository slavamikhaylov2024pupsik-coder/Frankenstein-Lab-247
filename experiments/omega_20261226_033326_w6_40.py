import numpy as np
import brian2
from brian2 import NeuronGroup, ms, mV, volt, second

def simulate_system(steps=6):
    k_degrad = 0.05
    energy_gain = lambda k: k * 10.5
    
    # Define Brian2 model with explicit units
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    tau : second
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.tau = 20*ms
    
    header = f"{'Step':<10} | {'Efficiency':<12} | {'Power_mW':<12} | {'Membrane_V':<12}"
    print(header)
    print("-" * len(header))
    
    for i in range(steps):
        efficiency = 0.94 - (i * 0.0001) 
        power = energy_gain(k_degrad) * efficiency
        G.I = power * volt
        
        # Run for a small duration to update state
        brian2.run(1*ms)
        
        print(f"{i:<10} | {efficiency:<12.4f} | {power:<12.4f} | {G.v[0]/mV:<12.4f}")
        
simulate_system(6)

from rdkit import Chem
mol = Chem.MolFromSmiles('C1=CC(=CC=C1C(=O)O[Zn]2345O(=C(c6ccc(cc6)C(=O)O2)C(=O)O3)C(=O)O4)C(=O)O5')
print(f"\nMOF Unit Cell SMILES Validity: {mol is not None}")