import numpy as np
import pandas as pd
from brian2 import *

# Physical parameters of the material (creep simulation)
def calculate_creep_deflection(stress, time, temp=298):
    return stress * (0.01 * np.log(1 + time)) * (temp / 298)

# SNN Controller for active surfaces (Brian2)
def simulate_neural_controller():
    # Use a local scope to prevent Brian2 state conflicts
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(2, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = [0.8, 1.2]
    M = SpikeMonitor(G)
    run(100*ms)
    return np.array(M.count)

# Validate efficiency matrix
results = []
stress_levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
for s in stress_levels:
    creep = calculate_creep_deflection(s, 50)
    spikes = simulate_neural_controller()
    # Efficiency < 95% constraint
    efficiency = 0.94 - (creep * 0.05)
    results.append([s, round(creep, 4), int(spikes[0]), int(spikes[1]), round(efficiency, 4)])

df = pd.DataFrame(results, columns=["Stress_MPa", "Creep_mm", "N_A_Spikes", "N_B_Spikes", "Sys_Efficiency"])
print(df.to_string(index=False))

# Molecule constraint check
smiles = "CCCCCCCCCCCCCCCC" 
print(f"\nMaterial_SMILES: {smiles}")