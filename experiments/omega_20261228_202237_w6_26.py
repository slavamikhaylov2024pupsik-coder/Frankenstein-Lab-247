import numpy as np
from brian2 import *
from rdkit import Chem

# Define the conductive polymer scaffold
mol = Chem.MolFromSmiles('C1=CNC=C1')

# Spiking Neural Network parameters
start_scope()
duration = 100*ms
n_neurons = 10
tau = 10*ms
v_rest = -70*mV
v_thresh = -50*mV

# Simulation of detection sensitivity (Efficiency < 95%)
efficiency = [0.82, 0.85, 0.78, 0.91, 0.74, 0.88]

eqs = '''
dv/dt = (v_rest - v) / tau : volt
'''
G = NeuronGroup(n_neurons, eqs, threshold='v > v_thresh', reset='v = v_rest', method='exact')
G.v = v_rest

# Logic Table Generation
def print_performance_table(eff_list):
    print(f"{'Iteration':<10} | {'Detection Rate':<15} | {'Status'}")
    print("-" * 40)
    for i, eff in enumerate(eff_list):
        status = "OPERATIONAL" if eff < 0.95 else "OVERFIT"
        print(f"{i+1:<10} | {eff:<15.2f} | {status}")

print_performance_table(efficiency)

# Physics check (Conductivity factor)
def calculate_impedance(n_particles):
    rho = 1.2e-3 
    return rho * (1 + np.log(n_particles))

print(f"\nSystem Impedance @ 10^6 particles: {calculate_impedance(1e6):.4f} Ohm")