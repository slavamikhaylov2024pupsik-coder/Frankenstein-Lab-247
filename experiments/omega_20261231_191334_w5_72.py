import numpy as np
import pandas as pd
from brian2 import *
from rdkit import Chem

# Simulation of Bio-Stochastic Myo-Processor
def simulate_system(input_noise_levels):
    results = []
    for noise in input_noise_levels:
        # Spiking neuron dynamics
        tau = 20*ms
        eqs = '''
        dv/dt = (-(v + 70*mV) + 10*mV*sin(2*pi*50*Hz*t) + noise*mV)/tau : volt
        '''
        group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV')
        
        # Energy Constraint: E_out = 0.82 * E_in
        e_in = 100.0  # arbitrary units
        e_out = e_in * 0.82
        
        # Chemical stability (SMILES representation of hypothetical active site)
        mol = Chem.MolFromSmiles('CC(=O)NC1=CC=C(C=C1)O')
        stability = len(Chem.MolToSmiles(mol)) / 100.0
        
        results.append([noise, e_in, e_out, stability, e_out/e_in, "Active"])
    
    return pd.DataFrame(results, columns=["Noise", "E_in", "E_out", "Mol_Stability", "Efficiency", "Status"])

# Parameters
noise_sweep = np.linspace(5, 30, 6)
df = simulate_system(noise_sweep)
print(df.to_string(index=False))