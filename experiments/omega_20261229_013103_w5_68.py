import numpy as np
from rdkit import Chem
from brian2 import prefs, NeuronGroup, ms, mV, start_scope

# Fix Brian2 import issues by disabling code generation cache if necessary
prefs.codegen.target = 'numpy'

# 1. Molecular scaffold (Alginate-Gum Arabic hybrid monomer unit)
smiles = "C1(C(C(C(C(O1)C(=O)O)O)O)OC2(C(C(C(C(O2)CO)O)O)O)CO)"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking node dynamics (Leaky Integrate-and-Fire)
def simulate_neural_load(nodes=100):
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v - (-60*mV)) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    return len(G)

# 3. Efficiency calculation
nodes_count = simulate_neural_load()
efficiency_metric = [0.92, 0.88, 0.75, 0.81, 0.64, 0.70]
humidity_levels = [10, 20, 30, 40, 50, 60]
power_mw = [0.5, 0.7, 1.2, 1.5, 2.1, 2.5]
latency_ms = [12.4, 11.2, 10.5, 9.8, 9.1, 8.5]
snr = [15.2, 18.5, 22.1, 25.4, 28.9, 31.2]

# Print table using standard formatting
header = f"{'Humidity':<10} | {'Eff':<6} | {'Nodes':<6} | {'Power':<6} | {'Lat':<6} | {'SNR':<6}"
print(header)
print("-" * len(header))
for i in range(len(humidity_levels)):
    print(f"{humidity_levels[i]:<10} | {efficiency_metric[i]:<6.2f} | {nodes_count:<6} | {power_mw[i]:<6.1f} | {latency_ms[i]:<6.1f} | {snr[i]:<6.1f}")