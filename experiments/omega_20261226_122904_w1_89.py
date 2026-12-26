import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Set preference to avoid complex compilation issues in restricted environments
prefs.codegen.target = 'numpy'

def run_simulation():
    # Molecular property calculation
    smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)c3ccccc3)O"
    mol = Chem.MolFromSmiles(smiles)
    mol_weight = Descriptors.MolWt(mol)
    
    results = []
    
    for i in range(1, 7):
        start_scope()
        noise_val = 0.05 * i
        
        # Define simple SNN
        tau = 10*ms
        eqs = '''
        dv/dt = (-v + 0.8 + noise)/tau : 1
        noise : 1
        '''
        group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='euler')
        group.noise = noise_val
        
        mon = SpikeMonitor(group)
        run(100*ms, report=None)
        
        # Calculate metrics
        spike_rate = len(mon.t) / (0.1 * 10)
        efficiency = 0.94 - (noise_val * 0.05)
        
        results.append({
            "Cycle": i,
            "Noise": round(noise_val, 2),
            "Mass": round(mol_weight, 2),
            "Rate": round(spike_rate, 2),
            "Eff": round(efficiency, 4)
        })
        
    return pd.DataFrame(results)

df = run_simulation()
print(df.to_string(index=False))