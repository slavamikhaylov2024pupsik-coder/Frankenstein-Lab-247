import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.stats import entropy

# Set Brian2 preference to avoid compilation issues in restricted environments
prefs.codegen.target = 'numpy'

def simulate_neural_response():
    start_scope()
    tau = 10*ms
    eqs = '''dv/dt = (I - v)/tau : 1
             I : 1'''
    neurons = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
    neurons.I = 1.5
    monitor = SpikeMonitor(neurons)
    run(50*ms)
    return float(monitor.num_spikes) / 500.0

mol = Chem.MolFromSmiles('C1=C2C(=C1)N3C2=C4C=CC=C43')
efficiency_baseline = 0.92

results = []
for i in range(6):
    strain = 0.01 * (i + 1)
    efficiency = efficiency_baseline - (strain * 0.5)
    spikes = simulate_neural_response()
    results.append([i, strain, efficiency, spikes])

print(f"{'ID':<3} | {'Strain':<6} | {'Efficiency':<10} | {'Spiking_Rate'}")
print("-" * 45)
for row in results:
    print(f"{int(row[0]):<3} | {row[1]:.2f}   | {row[2]:.4f}     | {row[3]:.4f}")

data = np.array([r[2] for r in results])
ent = entropy(data)
print(f"\nOntological Entropy: {ent:.4f}")