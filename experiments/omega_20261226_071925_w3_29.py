import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, start_scope, prefs
from rdkit import Chem

def calculate_efficiency(polymer_degradation, diffraction_index):
    return (1 - np.exp(-polymer_degradation * 0.5)) * (diffraction_index / (1 + diffraction_index))

def run_neural_simulation():
    start_scope()
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(5, eqs, threshold='v>1', reset='v=0')
    G.I = [0.1, 0.3, 0.5, 0.7, 0.9]
    mon = SpikeMonitor(G)
    run(100*ms)
    return mon.num_spikes

data = []
for i in range(1, 7):
    deg = i * 0.12
    idx = i * 1.5
    eff = calculate_efficiency(deg, idx) * 90
    spikes = run_neural_simulation()
    data.append([i, round(deg, 2), round(idx, 2), round(eff, 2), spikes])

header = f"{'Iteration':<10} | {'Degradation':<12} | {'Index':<8} | {'Efficiency%':<12} | {'Spikes':<6}"
print(header)
print("-" * len(header))
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<8} | {row[3]:<12} | {row[4]:<6}")

mol = Chem.MolFromSmiles('C(C)C.Cl[Ag]')
print(f"\nSMILES Descriptor: {Chem.MolToSmiles(mol)}")