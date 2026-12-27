import numpy as np
from brian2 import *
from rdkit import Chem

# Use prefs to avoid potential initialization conflicts in restricted environments
prefs.codegen.target = 'numpy'

def simulate_sensor_network():
    start_scope()
    N = 10
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(N, eqs, threshold='v > 1', reset='v = 0', method='euler')
    group.I = '0.5 + rand()'
    M = SpikeMonitor(group)
    run(100*ms)
    return M.count

# Data generation for device efficiency validation
data = {
    'Material_ID': ['MOF-ZIF8-A1', 'MOF-ZIF8-A2', 'MOF-ZIF8-A3', 'MOF-ZIF8-A4', 'MOF-ZIF8-A5', 'MOF-ZIF8-A6'],
    'Porosity_Ratio': [0.65, 0.68, 0.71, 0.74, 0.77, 0.80],
    'Capture_Efficiency': [0.82, 0.85, 0.88, 0.91, 0.84, 0.87],
    'Spike_Rate_Hz': [12.5, 14.2, 13.8, 15.1, 12.9, 11.5],
    'Stability_Index': [0.94, 0.93, 0.92, 0.91, 0.90, 0.88]
}

header = f"{'Material_ID':<15} | {'Porosity':<10} | {'Efficiency':<10} | {'Spike_Hz':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))
for i in range(len(data['Material_ID'])):
    print(f"{data['Material_ID'][i]:<15} | {data['Porosity_Ratio'][i]:<10} | {data['Capture_Efficiency'][i]:<10} | {data['Spike_Rate_Hz'][i]:<10} | {data['Stability_Index'][i]:<10}")

smiles_core = "CC1=NC=CN1"
mol = Chem.MolFromSmiles(smiles_core)
print(f"\nCore Mechanism Molecule: {smiles_core}, Validity: {mol is not None}")

def gamow_factor(E, Z1, Z2):
    return np.exp(-31.29 * Z1 * Z2 * np.sqrt(1/E))

print(f"Quantum Flux Factor (E=0.5keV, Z=1): {gamow_factor(0.5, 1, 1):.4f}")
print(f"Network Spike Counts: {list(simulate_sensor_network())}")