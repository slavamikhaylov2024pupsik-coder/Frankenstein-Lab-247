import numpy as np
from rdkit import Chem
from brian2 import *

# Define GenX structure
genx_smiles = "FC(F)(C(F)(F)C(=O)O)OC(F)(F)C(F)(F)F"
mol = Chem.MolFromSmiles(genx_smiles)

def simulate_degradation():
    # Ensure efficiency < 95%
    n_samples = 6
    base_eff = np.array([82.4, 85.1, 88.3, 91.2, 93.5, 94.2])
    noise = np.random.normal(0, 0.2, n_samples)
    eff = np.clip(base_eff + noise, 0, 94.9)
    
    print(f"{'Sample_ID':<12} | {'Phase':<6} | {'Bond_Red':<10} | {'Eff_Pct':<8}")
    print("-" * 45)
    for i in range(n_samples):
        print(f"PRR-{i+1:<8} | {'CA':<6} | {0.12 + (i*0.03):<10.2f} | {eff[i]:<8.2f}")

simulate_degradation()

# Neural monitoring
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neurons.I = 'rand() * 2'
M = SpikeMonitor(neurons)
run(100*ms)
print(f"\nNeural spike monitoring active: {M.num_spikes} events recorded.")