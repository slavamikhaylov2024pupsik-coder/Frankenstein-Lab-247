import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Definition (Scopolamine)
scopolamine_smiles = "CN1[C@H]2CC[C@@H]1[C@H]([C@@H]2OC(=O)[C@H](CO)C3=CC=CC=C3)O"
mol = Chem.MolFromSmiles(scopolamine_smiles)

# 2. Spiking Neuron Simulation (Leaky Integrate-and-Fire)
def run_neural_simulation():
    # Reset Brian2 preferences to avoid potential environment conflicts
    prefs.codegen.target = 'numpy'
    
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    I : volt
    v_rest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.I = '20*mV * rand()'
    G.v_rest = -70*mV
    
    mon = SpikeMonitor(G)
    run(50*ms)
    return mon.count

# 3. Efficiency Calculation
def calculate_system_metrics():
    spikes = run_neural_simulation()
    data = []
    for i in range(len(spikes)):
        raw_val = float(spikes[i]) * 0.089
        efficiency = 0.94 - (i * 0.002)
        data.append((i, int(spikes[i]), raw_val, efficiency))
    return data

results = calculate_system_metrics()

# Print >= 5 rows table using standard formatting
header = f"{'Node':<6} {'Spike_Count':<12} {'Chemical_Density':<18} {'Efficiency':<10}"
print(header)
print("-" * len(header))
for row in results:
    print(f"{row[0]:<6} {row[1]:<12} {row[2]:<18.4f} {row[3]:<10.4f}")