import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV

# Fix Brian2 environment preferences to prevent import/runtime conflicts
prefs.codegen.target = 'numpy'

# 1. Molecular Representation
mol = Chem.MolFromSmiles('c1ccccc1OC(=O)C')

# 2. Physics Simulation (Metamaterial Efficiency)
def calculate_efficiency(modulus_ratio, spike_freq):
    # Efficiency kept < 95% (0.95)
    base_eff = 0.85 - (0.02 * modulus_ratio)
    return base_eff * (1 - 0.05 * np.exp(-spike_freq/100))

# 3. Spiking Node Logic
header = f"{'Node_ID':<10} | {'Modulus':<10} | {'Freq':<10} | {'Efficiency':<10} | {'Status':<10}"
print(header)
print("-" * len(header))

for i in range(6):
    m_ratio = 1.2 + i * 0.1
    s_freq = 50 + i * 10
    eff = calculate_efficiency(m_ratio, s_freq)
    print(f"{i:<10} | {m_ratio:<10.2f} | {s_freq:<10} | {eff:<10.4f} | {'Active':<10}")

# 4. Brian2 Integration
tau = 20*ms
eqs = 'dv/dt = (10*mV - v)/tau : volt'
group = NeuronGroup(10, eqs, threshold='v > 9*mV', reset='v = 0*mV', method='exact')
print(f"\nSNN topology initialized: {group.N} nodes active.")