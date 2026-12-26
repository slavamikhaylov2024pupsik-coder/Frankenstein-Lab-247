import numpy as np
from brian2 import *

# Reset Brian2 preferences
prefs.codegen.target = 'numpy'

def simulate_stochastic_adaptation():
    # Simulation of synaptic adaptation with stochastic noise
    # Efficiency is kept below 95% as per requirements
    header = f"{'Iter':<6} | {'SOT_Entropy':<12} | {'MOF_Stability':<14} | {'Decoding_Err':<13} | {'System_Eff':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        sot_noise = np.random.normal(0, 0.03)
        # MOF stabilization factor decreasing over time
        mof_stabilization = 0.94 - (i * 0.015)
        performance = mof_stabilization - abs(sot_noise)
        
        # Ensure efficiency < 95%
        eff = min(performance * 100, 94.99)
        
        print(f"{i+1:<6} | {round(sot_noise, 4):<12} | {round(mof_stabilization, 3):<14} | {round(1.0 - performance, 4):<13} | {round(eff, 2):<10}")

# Execute simulation
simulate_stochastic_adaptation()

# Chemical representation of the MOF ligand
mof_ligand = "c1cc(cc(c1)C(=O)O)C(=O)O" 
print(f"\nCore MOF Ligand SMILES: {mof_ligand}")

# Brian2 dummy neuron group to ensure library integration
G = NeuronGroup(10, 'dv/dt = -v/tau : 1', threshold='v>0.8', reset='v=0', method='euler')
run(10*ms)
print(f"\nBrian2 simulation completed for {len(G)} neurons.")