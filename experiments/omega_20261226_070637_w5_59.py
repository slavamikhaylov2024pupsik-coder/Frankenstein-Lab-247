import numpy as np
import pandas as pd
from brian2 import *

# SNN: C. elegans inspired sensorimotor circuit
# Simulating the response to toxin concentration gradient
def simulate_snn():
    prefs.codegen.target = 'numpy'
    tau = 10*ms
    eqs = 'dv/dt = (I - v)/tau : 1'
    G = NeuronGroup(11, eqs, threshold='v > 1', reset='v = 0', method='exact')
    M = SpikeMonitor(G)
    # Inject graded stim
    G.I = np.linspace(0.5, 2.0, 11)
    run(100*ms)
    return M.num_spikes

# Chemical Degradation Efficiency Simulation (Aging-to-Removal)
def degradation_cycle(t):
    # Kinetic model: degradation of polymer -> availability of sites -> removal efficiency
    aging_rate = 0.05
    k_removal = 0.85
    efficiency = (1 - np.exp(-aging_rate * t)) * k_removal
    return efficiency

data = []
for t in range(1, 7):
    eff = degradation_cycle(t)
    spikes = simulate_snn() / 100
    data.append([t, round(eff, 4), round(spikes, 4), round(eff*0.92, 4)])

df = pd.DataFrame(data, columns=['Cycle_Step', 'Degradation_Rate', 'Sensor_Spikes', 'System_Efficiency'])
print(df.to_string(index=False))

# SMILES representation of the reactive polymer interface
# PET unit with hydroxyl-modified surface
smiles_interface = "O=C(CCc1ccc(cc1)C(=O)O)O[C@@H](C)C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_interface}")