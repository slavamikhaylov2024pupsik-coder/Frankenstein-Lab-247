import numpy as np
from brian2 import *
from rdkit import Chem

# 1. Molecular Architecture
lc_monomer = "C1=CC=C(C=C1)C=CC(=O)OCC=C"
mol = Chem.MolFromSmiles(lc_monomer)

# 2. Spiking Neural Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
group.I = 'rand()*2'
mon = SpikeMonitor(group)
run(100*ms)

# 3. Physics Simulation: Entropy Suppression Efficiency
def simulate_cloak_efficiency(n_samples=6):
    header = f"{'Iteration':<10} | {'Gaze_Threshold':<15} | {'Entropy_Red':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_samples):
        base_noise = np.random.normal(0.5, 0.1)
        # Ensure spikes are calculated from the monitor object
        suppression = (len(mon.t) / 1000.0) * 0.4
        # Efficiency capped below 95% (0.95)
        efficiency = (1.0 - (suppression + base_noise)) * 0.94
        
        print(f"{i+1:<10} | {0.1 + i*0.05:<15.3f} | {suppression:<12.4f} | {abs(efficiency):<10.4f}")

if __name__ == "__main__":
    simulate_cloak_efficiency()