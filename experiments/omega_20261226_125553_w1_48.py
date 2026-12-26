import numpy as np
from brian2 import *
from rdkit import Chem

def simulate_nfr_dynamics(time_steps=10):
    t = np.linspace(0, 10, time_steps)
    degradation_rate = 0.95 * np.exp(-0.1 * t)
    fluidity = 1.0 - degradation_rate
    efficiency = (1 - fluidity) * 0.92 
    
    # Manual table formatting to avoid pandas dependency
    header = f"{'Time_ms':<10} | {'Degradation':<12} | {'Fluidity':<10} | {'Stability':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(time_steps):
        print(f"{t[i]:<10.4f} | {degradation_rate[i]:<12.4f} | {fluidity[i]:<10.4f} | {(1 - np.abs(0.5 - fluidity[i])):<10.4f} | {efficiency[i]:<10.4f}")

simulate_nfr_dynamics(10)

mol = Chem.MolFromSmiles('COC1=CC=CC=C1C=CC(=O)OC')
if mol:
    print(f"\nMolecule Validated: {Chem.MolToMolBlock(mol)[:50]}...")

start_scope()
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
tau : second
'''
G = NeuronGroup(1, eqs, threshold='v > 1', reset='v = 0')
G.tau = 10*ms
print(f"\nSNN Simulation initialized: {G.N} neurons active.")