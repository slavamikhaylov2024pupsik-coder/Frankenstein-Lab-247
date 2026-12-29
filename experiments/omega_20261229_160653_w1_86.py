import numpy as np
from brian2 import *

# Constant parameters
temp = 300  # Kelvin
boltzmann = 1.38e-23
spin_coupling_factor = 0.85  # Efficiency < 95%
ion_mobility = 1.2e-9  # m^2/V*s

def calculate_synaptic_conductance(spin_density, ion_conc):
    return spin_coupling_factor * spin_density * ion_mobility * ion_conc

# Simulation of 6 time points
data = []
headers = ["Time_Step", "Spin_Density", "Ion_Conc", "Conductance"]
for t in range(6):
    s = np.random.uniform(0.1, 0.9)
    c = np.random.uniform(100, 500)
    g = calculate_synaptic_conductance(s, c)
    data.append([t, s, c, g])

# Print table manually
print(f"{headers[0]:<10} | {headers[1]:<15} | {headers[2]:<10} | {headers[3]:<15}")
print("-" * 60)
for row in data:
    print(f"{row[0]:<10} | {row[1]:<15.4f} | {row[2]:<10.2f} | {row[3]:<15.8e}")

# Chemical representation
smiles_carrier = "CCCCN1C=C(N=C1)C.F[P-](F)(F)(F)(F)F"
print(f"\nMatrix Electrolyte SMILES: {smiles_carrier}")

# Brian2 Spiking Check
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v) + I*ohm)/tau : volt
I : amp
'''
group = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
print(f"\nNeuron group initialized with {len(group)} active channel.")