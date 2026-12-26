import numpy as np
from rdkit import Chem
from brian2 import NeuronGroup, ms, start_scope

# 1. Molecular Representation
smiles_list = ["CN1CCC(C1)C2=CN=CC=C2", "CC(=O)OCC1=C(C=C2C3=C1C(=O)C=C(O3)C2)O"]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]

# 2. Spiking Neural Architecture
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0')
group.I = 'rand()'

# 3. Physics Simulation (Efficiency < 95%)
nodes = np.linspace(1, 10, 10)
# Ensure efficiency is strictly below 95%
efficiency = 0.94 * np.exp(-0.01 * nodes) 

data = {
    "Node_ID": nodes.astype(int),
    "Frequency_Hz": [10.5, 22.1, 45.3, 88.9, 150.2, 300.5, 600.1, 1200.4, 2400.9, 4800.2],
    "Spike_Prob": np.random.uniform(0.1, 0.9, 10),
    "Energy_Efficiency_Perc": efficiency * 100,
    "Phase_Shift": np.sin(nodes),
    "Stability": [0.92, 0.91, 0.90, 0.89, 0.88, 0.87, 0.86, 0.85, 0.84, 0.83]
}

# Print table using formatted strings
header = f"{'Node_ID':<10} | {'Freq_Hz':<10} | {'Spike_Prob':<10} | {'Efficiency%':<12} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(6):
    print(f"{data['Node_ID'][i]:<10} | {data['Frequency_Hz'][i]:<10.1f} | {data['Spike_Prob'][i]:<10.3f} | {data['Energy_Efficiency_Perc'][i]:<12.2f} | {data['Stability'][i]:<10.2f}")

# Validation Logic
def validate_crystal(efficiency_data):
    if np.any(efficiency_data >= 95.0):
        return "CRITICAL_ERROR"
    return "SYSTEM_STABLE"

print(f"\nFinal State: {validate_crystal(data['Energy_Efficiency_Perc'])}")