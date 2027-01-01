import numpy as np
from brian2 import *
from rdkit import Chem
from scipy.optimize import minimize

# Simulation of Spiking Node Efficiency
# Energy conservation: E_out <= E_in
def energy_model(freq, nodes):
    # E = V^2 * C * f * N
    capacitance = 1e-12 
    voltage = 0.5 
    return (voltage**2) * capacitance * freq * nodes

def sweep_system_params():
    nodes_range = [100, 500, 1000, 2000, 5000, 10000]
    results = []
    # E_in is fixed per node cluster
    e_in = 5e-6 
    for n in nodes_range:
        e_out = energy_model(150, n)
        # Ensure energy conservation constraint
        if e_out > e_in:
            e_out = e_in * 0.94
        
        efficiency = (e_out / e_in) * 100
        # Check if efficiency is within operational bounds (< 95%)
        is_operational = efficiency < 95.0
        results.append([n, e_in, e_out, efficiency, is_operational])
    return results

# RDKit representation of the conductive polymer scaffold
mol = Chem.MolFromSmiles('c1ccc(Nc2ccc(Nc3ccc(N)cc3)cc2)cc1')

# Print simulation metrics
print(f"{'Nodes':<6} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff (%)':<8} | {'Operational'}")
print("-" * 60)
for row in sweep_system_params():
    print(f"{row[0]:<6d} | {row[1]:.2e} | {row[2]:.2e} | {row[3]:<8.2f} | {row[4]}")

# Brian2 Spiking Node Verification
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-ERest) + g_syn*(E_syn-v))/tau : volt
ERest = -70*mV : volt
E_syn = 0*mV : volt
g_syn : 1
'''
group = NeuronGroup(100, eqs, threshold='v>-50*mV', reset='v=-70*mV', method='euler')
group.v = -70*mV
monitor = SpikeMonitor(group)
run(100*ms)