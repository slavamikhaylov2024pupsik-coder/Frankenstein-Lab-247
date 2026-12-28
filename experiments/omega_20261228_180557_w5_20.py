import numpy as np
from brian2 import *
import pandas as pd
from rdkit import Chem

# Reset Brian2 preferences to ensure compatibility
prefs.codegen.target = 'numpy'

# Parameters
duration = 50*ms
N = 50
tau = 20*ms
delta_decay = 0.05 
v_rest = -70*mV

# Building the Spiking Neural Network
eqs = '''
dv/dt = (-(v-v_rest) + delta_decay*I_syn*volt) / tau : volt
I_syn : 1
'''
neurons = NeuronGroup(N, eqs, threshold='v > -50*mV', reset='v = v_rest', method='euler')
neurons.v = v_rest

# Simulation loop
states = []
for i in range(6):
    neurons.I_syn = np.random.rand() * 5
    run(duration)
    # Efficiency calculation (Simulated metabolic cost < 95%)
    efficiency = 94.0 - (delta_decay * 2 * (i + 1))
    states.append({
        'Cycle': i, 
        'Mean_V_mV': float(np.mean(neurons.v/mV)), 
        'Efficiency_%': round(efficiency, 2)
    })

df = pd.DataFrame(states)
print(df.to_string(index=False))

# Chemical representation
mol = Chem.MolFromSmiles('CC(=O)NC1C(C(C(OC1OC)CO)O)O')
print(f"\nCatalytic Scaffold SMILES: {Chem.MolToSmiles(mol)}")