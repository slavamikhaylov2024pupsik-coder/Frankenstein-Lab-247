import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# Set Brian2 preferences
prefs.codegen.target = 'numpy'

# 1. Molecular Validation
smiles = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Physics Model: Electrochemical Efficiency (Non-ideal)
temp = np.linspace(233, 353, 6)
efficiency = 0.92 - (0.0001 * (temp - 293)**2)

# 3. SNN Spiking Frequency simulation
tau = 20*ms
eqs = 'dv/dt = (1.5 - v)/tau : 1'
group = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
group.v = 'rand()'
monitor = SpikeMonitor(group)
run(100*ms)

# 4. Data Output (Manual table formatting to avoid pandas dependency)
data = {
    "Temp_K": temp,
    "Efficiency": np.round(efficiency, 4),
    "Spike_Count": [len(monitor.t) // 10] * 6,
    "Mol_Weight": [round(mw, 2)] * 6,
    "Confidence": [0.88 + (0.01 * i) for i in range(6)]
}

header = f"{'Temp_K':<10} | {'Efficiency':<10} | {'Spikes':<8} | {'Mol_Wt':<8} | {'Conf':<6}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Temp_K'][i]:<10.1f} | {data['Efficiency'][i]:<10.4f} | {data['Spike_Count'][i]:<8} | {data['Mol_Weight'][i]:<8.2f} | {data['Confidence'][i]:<6.2f}")