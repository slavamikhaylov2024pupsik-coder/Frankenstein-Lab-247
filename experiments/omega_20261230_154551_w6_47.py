import numpy as np
from brian2 import *

EFFICIENCY_LIMIT = 0.95
VOLTAGE_RANGE = np.linspace(0.5, 1.2, 6)

def calculate_performance(voltage):
    energy_in = 1.5 * voltage 
    capture_rate = 0.82 * (voltage / 1.2)
    energy_out = energy_in * capture_rate
    
    if energy_out > energy_in * EFFICIENCY_LIMIT:
        energy_out = energy_in * EFFICIENCY_LIMIT
    
    return energy_in, energy_out, capture_rate

def run_snn_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 2.0
    M = SpikeMonitor(G)
    run(50*ms)
    return len(M.t)

results = []
for v in VOLTAGE_RANGE:
    e_in, e_out, cap = calculate_performance(v)
    spikes = run_snn_controller()
    results.append([v, e_in, e_out, cap, spikes, e_out/e_in])

header = f"{'Voltage':>8} | {'E_in':>8} | {'E_out':>8} | {'Efficiency':>10} | {'Spikes':>6}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:8.2f} | {row[1]:8.3f} | {row[2]:8.3f} | {row[3]:10.3f} | {row[4]:6d}")

surface_smiles = "O=C(O)C1=CC=C(C=C1)C(=O)O"
print(f"\nTarget Surface SMILES: {surface_smiles}")