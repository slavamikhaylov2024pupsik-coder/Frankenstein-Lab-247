import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular scaffold
smiles = "CC(C)CC(C)CC"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Spiking Node Model
def run_simulation():
    b2.start_scope()
    # Use a simple leaky integrate-and-fire model
    tau = 20*b2.ms
    eqs = '''
    dv/dt = (-(v - (-70*b2.mV)) + 25*b2.mV)/tau : volt
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v>-50*b2.mV', reset='v=-70*b2.mV', method='euler')
    G.v = -70*b2.mV
    M = b2.SpikeMonitor(G)
    b2.run(100*b2.ms)
    return M.num_spikes

# 3. Calculation of Efficiency Metrics
steps = 6
data = []
for i in range(steps):
    # Ensure efficiency < 95%
    soc = 0.94 - (i * 0.02)
    spikes = run_simulation()
    # Calculate efficiency based on degradation and spike load
    efficiency = soc * (1.0 - (spikes / 1000.0))
    data.append([i, round(soc, 3), spikes, round(efficiency, 4)])

print(f"{'Iteration':<10} | {'SoC_Level':<10} | {'Spike_Count':<12} | {'Net_Efficiency':<15}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<15}")