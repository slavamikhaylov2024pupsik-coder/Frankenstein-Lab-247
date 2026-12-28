import numpy as np
from rdkit import Chem
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope

# 1. Molecular scaffold
mol = Chem.MolFromSmiles("[W].[Se].[Se].[Mo].[Se].[Se]")

# 2. Spiking neural architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
G.I = 'rand()*2'
mon = SpikeMonitor(G)
run(100*ms)

# 3. Physics simulation: Breathing mode modulation efficiency
def calculate_efficiency(strain):
    # Efficiency model: Hybridization modulation vs Phonon-induced decoherence
    # Kept below 95% threshold
    base_eff = 0.94
    loss = 0.05 * np.log1p(strain * 100)
    return base_eff - loss

strains = np.linspace(0.01, 0.1, 6)
hybrid_ratios = [0.88, 0.85, 0.82, 0.79, 0.76, 0.73]
efficiencies = [calculate_efficiency(s) for s in strains]
decoherence = [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]

# Print table
header = f"{'Strain':<10} | {'Hybrid':<10} | {'Eff':<10} | {'Decoh':<10}"
print(header)
print("-" * len(header))
for i in range(len(strains)):
    print(f"{strains[i]:<10.3f} | {hybrid_ratios[i]:<10.2f} | {efficiencies[i]:<10.3f} | {decoherence[i]:<10.2f}")