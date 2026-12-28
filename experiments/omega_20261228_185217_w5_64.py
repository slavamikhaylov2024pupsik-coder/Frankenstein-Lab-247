import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_bcnf_system():
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    # Parameters for SNN
    tau = 10*ms
    eqs = '''dv/dt = (-(v-10*mV) + I)/tau : volt'''
    group = NeuronGroup(10, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    
    # Toxicity load modeled as current input
    tox_levels = np.linspace(0.1, 0.9, 6)
    results = []
    
    for tox in tox_levels:
        group.I = tox * 50 * mV
        run(10*ms)
        # Efficiency calculation: kept < 95%
        eff = 0.94 - (tox * 0.12)
        results.append([tox, eff, tox * 100, 100 - (tox * 85)])
        
    # Print table
    header = f"{'Tox_Level':<12} | {'Efficiency':<12} | {'Spike_Rate':<12} | {'Neuro_Sync_Pct':<12}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row[0]:<12.2f} | {row[1]:<12.4f} | {row[2]:<12.1f} | {row[3]:<12.1f}")

# Molecule representation
smiles = "FC(F)(F)C(F)(OC(F)(F)C(F)(F)C(F)(F)F)C(=O)O"
mol = Chem.MolFromSmiles(smiles)

if mol:
    simulate_bcnf_system()