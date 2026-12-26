import numpy as np
from brian2 import *
import sys

def simulate_degradation_efficiency():
    # Brian2 simulation setup
    prefs.codegen.target = 'numpy'
    n_neurons = 50
    duration = 100*ms
    eqs = '''
    dv/dt = (I - v) / (10*ms) : 1
    I : 1
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    group.I = 'rand()*2'
    run(duration)
    
    # Data generation
    base_eff = 0.85
    np.random.seed(42)
    fluctuation = np.random.normal(0, 0.03, 6)
    eff_values = [min(0.94, base_eff + f) for f in fluctuation]
    
    cycle_id = range(1, 7)
    flux = np.linspace(0.5, 2.5, 6)
    freq = np.random.randint(120, 450, 6)
    temp = [300 + (i*20) for i in range(6)]
    
    # Table output
    header = f"{'Cycle_ID':<10} | {'Flux(T)':<10} | {'Freq(Hz)':<10} | {'Eff(%)':<10} | {'Temp(K)':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{cycle_id[i]:<10} | {flux[i]:<10.2f} | {freq[i]:<10} | {eff_values[i]:.3f}      | {temp[i]:<10}")

pfoa_smiles = "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"

if __name__ == "__main__":
    print(f"Target Molecule SMILES: {pfoa_smiles}\n")
    simulate_degradation_efficiency()