import numpy as np
import pandas as pd
from brian2 import *

# Constant: E_in = Energy from pollutant degradation (Joules/sec)
# E_out = Spike generation energy
def simulate_system(degradation_rate_array):
    efficiency_limit = 0.95
    results = []
    
    for e_in in degradation_rate_array:
        # Physical constraint: energy conservation and entropy
        e_out = e_in * 0.82  # Simulated efficiency 82%
        
        # SNN Simulation: LIF Neuron dynamics
        tau = 20*ms
        v_rest = -70*mV
        v_thresh = -50*mV
        
        # Current input modulated by degradation energy
        input_current = (e_out * 1e6) * amp 
        
        # Calculate spike frequency (approximate)
        if input_current > 0:
            freq = input_current / (v_thresh - v_rest)
        else:
            freq = 0
            
        results.append([e_in, e_out, e_out/e_in, freq])
        
    return pd.DataFrame(results, columns=['E_in_J', 'E_out_J', 'Eff', 'Spike_Hz'])

# Run Sweep
e_in_sweep = np.linspace(0.1, 0.6, 6)
df = simulate_system(e_in_sweep)
print(df.to_string(index=False))

# Chemical representation of the reactive monomer (crosslinker)
# SMILES: PFAS-degrading catalyst functionalized monomer
# C=CC(=O)OCC(F)(F)C(F)(F)C(F)(F)C(F)(F)O
from rdkit import Chem
mol = Chem.MolFromSmiles('C=CC(=O)OCC(F)(F)C(F)(F)C(F)(F)C(F)(F)O')
print(f"\nValidated SMILES: {Chem.MolToSmiles(mol)}")