import numpy as np
import brian2 as b2
from rdkit import Chem

b2.prefs.codegen.target = 'numpy'
b2.defaultclock.dt = 0.1 * b2.ms

def run_snn_simulation():
    tau = 10 * b2.ms
    eqs = '''dv/dt = (1.5 - v) / tau : 1'''
    G = b2.NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v = 'rand()'
    mon = b2.SpikeMonitor(G)
    b2.run(10 * b2.ms)
    return len(mon.t)

data = []
for i in range(1, 7):
    deg = 0.05 * i
    stiff = 1.0 / (deg + 0.1)
    stab = 1.0 / (deg * stiff + 1e-6)
    spikes = run_snn_simulation()
    efficiency = 0.94 - (deg * 0.1)
    data.append([i, deg, stiff, stab, spikes, efficiency])

print(f"{'Cycle':<6} {'Degradation':<12} {'Stiffness':<10} {'Stability':<10} {'Spikes':<8} {'Efficiency':<10}")
for row in data:
    print(f"{row[0]:<6} {row[1]:<12.3f} {row[2]:<10.3f} {row[3]:<10.3f} {row[4]:<8} {row[5]:<10.3f}")

mol = Chem.MolFromSmiles("CC(C(=O)NC(C)C)C")
if mol:
    print(f"\nValidated SMILES: {Chem.MolToSmiles(mol)}")