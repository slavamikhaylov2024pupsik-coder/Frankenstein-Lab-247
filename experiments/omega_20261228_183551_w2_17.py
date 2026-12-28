import numpy as np
from brian2 import *

# Bio-Excitonic Spiking Model Simulation
# Modeling the energy dissipation efficiency in MoSe2/WSe2 moire heterostructure
start_scope()
n_neurons = 100
tau = 20*ms
eqs = '''
dv/dt = (I_input - v)/tau : 1
I_input : 1
'''
group = NeuronGroup(n_neurons, eqs, threshold='v > 1', reset='v = 0')
group.I_input = '0.5 * rand()'

# Efficiency calculation based on exciton decay rates
def calculate_efficiency(iterations):
    header = f"{'Cycle':<10} | {'Strain':<15} | {'Efficiency':<12} | {'State':<10}"
    print(header)
    print("-" * len(header))
    
    # Efficiency constrained to < 95%
    base_efficiency = 0.92 
    for i in range(iterations):
        strain = np.random.uniform(0.01, 0.05)
        loss = 0.02 + (strain * 1.5)
        eff = base_efficiency - loss
        print(f"{i:<10} | {round(strain, 4):<15} | {round(eff, 4):<12} | {'ACTIVE':<10}")

calculate_efficiency(8)

# SMILES representation of the stabilization agent
smiles_interface = "O=[Ti]1(O[Ti](=O)O1)O"
print(f"\nInterface Molecule: {smiles_interface}")