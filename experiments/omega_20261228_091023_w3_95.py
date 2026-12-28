import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, run, ms, start_scope

# SMILES for DMT
smiles = "CN(C)CCC1=CNC2=CC=CC=C12"
mol = Chem.MolFromSmiles(smiles)

# Simulation of cycle: degradation-restoration
def simulate_cycle(steps=10):
    data = []
    energy_input = 1.0
    for i in range(steps):
        degradation = 0.065 
        efficiency = 1.0 - degradation
        output = energy_input * efficiency
        data.append([i, round(energy_input, 4), round(output, 4), round(efficiency * 100, 2)])
        energy_input = output
    return data

results = simulate_cycle(6)

# Print table without pandas
header = f"{'Cycle':<8} | {'Input':<10} | {'Output':<10} | {'Eff %':<8}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<8} | {row[1]:<10} | {row[2]:<10} | {row[3]:<8}")

# SNN model for actuator control
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
neuron = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
neuron.I = 1.2
run(10*ms)