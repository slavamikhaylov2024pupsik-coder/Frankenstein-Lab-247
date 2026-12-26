import numpy as np
from brian2 import *

# SNN simulation using Brian2
start_scope()
eqs = '''
dv/dt = (I - v) / (10 * ms) : 1
I : 1
'''
neurons = NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0')
neurons.I = [0.5, 0.7, 0.9, 1.1, 1.3]
run(100 * ms)

# Data generation
t = np.linspace(1, 6, 6)
degradation = 0.075 + (0.005 * t)
stiffness = 4.5 - (0.35 * t)
energy = 125 - (5 * t)
efficiency = 92.0 - (1.1 * t)

# Table formatting
headers = ["Cycle", "Degradation", "Stiffness", "Energy", "Efficiency", "State"]
data = []
for i in range(len(t)):
    state = "Rigid" if i < 2 else ("Trans" if i < 4 else "Fluid")
    data.append([int(t[i]), degradation[i], stiffness[i], int(energy[i]), efficiency[i], state])

print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<10} {headers[3]:<8} {headers[4]:<12} {headers[5]:<8}")
for row in data:
    print(f"{row[0]:<8} {row[1]:<12.3f} {row[2]:<10.2f} {row[3]:<8} {row[4]:<12.1f} {row[5]:<8}")

# Molecular structure
smiles = "CC(=C)C(=O)NC(C)C"
print(f"\nCore Monomer SMILES: {smiles}")