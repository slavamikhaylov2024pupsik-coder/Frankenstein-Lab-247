import numpy as np
from brian2 import *

def simulate_neural_control(n_neurons=100):
    start_scope()
    tau = 10*ms
    eqs = 'dv/dt = (-(v-10*mV) + I)/tau : volt'
    group = NeuronGroup(n_neurons, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    group.v = 0*mV
    group.I = 25*mV
    spikes = SpikeMonitor(group)
    run(100*ms)
    return len(spikes.t)

def chem_efficiency(intensity, time):
    k = 0.05
    return (1 - np.exp(-k * intensity * time)) * 0.94

data = []
header = ["Cycle", "Intensity", "Time_ms", "Spikes", "Efficiency_%"]
data.append(header)

for i in range(1, 7):
    intensity = i * 2.5
    time = i * 10
    efficiency = chem_efficiency(intensity, time)
    spikes = simulate_neural_control(n_neurons=50 + i*10)
    data.append([i, intensity, time, spikes, round(efficiency * 100, 2)])

for row in data:
    print(f"{str(row[0]):<8} | {str(row[1]):<10} | {str(row[2]):<8} | {str(row[3]):<7} | {str(row[4]):<12}")

smiles_monomer = "C=CC(=O)OCC(O)COC(=O)C=C"
print(f"\nTarget Molecule SMILES: {smiles_monomer}")