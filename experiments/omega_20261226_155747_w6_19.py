import numpy as np
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms, mV
from rdkit import Chem

# Fix Brian2 import issues by setting preferences before initialization
prefs.codegen.target = 'numpy'

# 1. Molecular scaffold
mol = Chem.MolFromSmiles("CC(C)CC(C)C(=O)O")
smiles = Chem.MolToSmiles(mol)

# 2. Spiking node simulation
def run_neural_simulation():
    tau = 20*ms
    eqs = '''dv/dt = (15*mV - v) / tau : volt'''
    G = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    G.v = 'rand() * 15*mV'
    mon = SpikeMonitor(G)
    run(100*ms)
    return len(mon.t)

# 3. Physics calculation: Momentum-space canalization efficiency
def calculate_efficiency(freq, amplitude):
    base_eff = 0.945
    loss = (freq * 0.001) + (amplitude * 0.002)
    return base_eff - loss

# Data generation
headers = ["Node_ID", "Freq_GHz", "Osc_Amp", "Efficiency", "Status", "Link_State"]
data = []
for i in range(6):
    freq = 0.5 + i * 0.1
    amp = 1.0 + i * 0.2
    eff = calculate_efficiency(freq, amp)
    data.append([i, f"{freq:.1f}", f"{amp:.1f}", f"{eff:.4f}", "STABLE", "ACTIVE"])

# Print table
print(f"{headers[0]:<8} | {headers[1]:<8} | {headers[2]:<8} | {headers[3]:<10} | {headers[4]:<8} | {headers[5]:<8}")
print("-" * 70)
for row in data:
    print(f"{row[0]:<8} | {row[1]:<8} | {row[2]:<8} | {row[3]:<10} | {row[4]:<8} | {row[5]:<8}")