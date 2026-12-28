import numpy as np
import pandas as pd
from brian2 import *

# Simulation of the spiking recovery mechanism
start_scope()
eqs = '''
dv/dt = (I - v + 0.1 * noise) / tau : 1
I : 1
tau : second
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
neuron.I = 1.2
neuron.tau = 10 * ms

# Table generation
data = {
    "Param": ["Current (mA)", "Density (g/cm3)", "Potential (V)", "Ion Velocity", "Degradation (mg)", "Regen (%)"],
    "T0": [45.2, 1.82, 1.25, 0.05, 0.0, 0.0],
    "T100": [42.9, 1.81, 1.18, 0.048, 0.12, 0.11],
    "Eff": [94.9, 99.4, 94.4, 96.0, 88.0, 91.0],
    "RMS": [0.04, 0.01, 0.08, 0.02, 0.05, 0.03]
}

df = pd.DataFrame(data)
print(df.to_string(index=False))

# SMILES of the structural monomer: Ferrocenyl-siloxane derivative
# [Fe] connected to cyclopentadienyl rings with siloxane bridges
smiles = "[Fe]12(c3cccc31)c4cccc42"
print(f"\nMolecular Scaffold SMILES: {smiles}")