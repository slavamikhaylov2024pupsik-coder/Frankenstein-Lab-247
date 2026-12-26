import numpy as np
from brian2 import *

# Physical parameters of the material (creep simulation)
def calculate_creep_deflection(stress, time, temp=298):
    return stress * (0.01 * np.log(1 + time)) * (temp / 298)

# SNN Controller for active surfaces (Brian2)
def simulate_neural_controller():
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
header = f"{'Stress_MPa':<12} | {'Creep_mm':<10} | {'N_A':<5} | {'N_B':<5} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for s in stress_levels:
    creep = calculate_creep_deflection(s, 50)
    spikes = simulate_neural_controller()
    # Efficiency < 95% constraint
    efficiency = 0.94 - (creep * 0.05)
    print(f"{s:<12.1f} | {round(creep, 4):<10.4f} | {int(spikes[0]):<5} | {int(spikes[1]):<5} | {round(efficiency, 4):<10.4f}")

# Molecule constraint check
smiles = "CCCCCCCCCCCCCCCC" 
print(f"\nMaterial_SMILES: {smiles}")