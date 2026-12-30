import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.integrate import odeint

# Define Alpinia nigra bioactive terpene (e.g., 1,8-Cineole)
mol = Chem.MolFromSmiles('CC1(C)C2CCC(C)(O2)CC1') 

def metabolic_energy_transfer(t, state_vars):
    # E_out <= E_in constraint (Energy conservation)
    E_in = 100.0
    efficiency = 0.85
    return E_in * efficiency * np.exp(-0.01 * t)

# SNN architecture: Spiking nodes representing motor intention
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0')
group.I = 'rand()*10'

# Simulation Sweep
print("Iteration | E_in | E_out | Efficiency | Spikes")
print("-" * 45)

for i in range(6):
    E_in = 100.0
    E_out = metabolic_energy_transfer(i, None)
    efficiency = E_out / E_in
    spike_count = int(np.sum(group.v > 0.5))
    
    print(f"{i:<10}| {E_in:<5.1f} | {E_out:<5.2f} | {efficiency:<10.2f} | {spike_count:<6}")
    
    # Update network state
    run(10*ms)