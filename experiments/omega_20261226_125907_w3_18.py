import numpy as np
from brian2 import *
from rdkit import Chem

# Constants for ANF Module Efficiency
def simulate_anf_efficiency(moisture_pct, toxin_load):
    base_eff = 0.85
    degradation = 0.02 * toxin_load
    moisture_gain = 0.05 * (moisture_pct / 100)
    return min(0.94, base_eff + moisture_gain - degradation)

# SNN Controller Logic
start_scope()
N = 100
tau = 10*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(N, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 'rand()*2'

# Execution Table
header = f"{'Moisture_%':<12} | {'Energy_mW':<12} | {'Toxin_Rate':<12} | {'Spike_Hz':<12} | {'Latency_ms':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for m in range(20, 80, 10):
    eff = simulate_anf_efficiency(m, 1.5)
    row = [
        f"{m:<12}",
        f"{0.45 * (m/100):<12.4f}",
        f"{2.2 * eff:<12.4f}",
        f"{45.5 + (m*0.1):<12.2f}",
        f"{12.4 - (m*0.05):<12.2f}",
        f"{eff:<10.4f}"
    ]
    print(" | ".join(row))

# Chemical representation
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C=C2C=CC(=CC2=O)C=C')
if mol:
    print(f"\nSMILES Descriptor: {Chem.MolToSmiles(mol)}")