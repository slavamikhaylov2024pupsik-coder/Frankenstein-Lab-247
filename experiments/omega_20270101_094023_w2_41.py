import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Modeling (SMILES: Phenol derivative for interface)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
mw = Descriptors.MolWt(mol)

# 2. Spiking Neuron Parameters (LIF Model)
start_scope()
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV
eqs = '''
dv/dt = (v_rest - v + I_ext) / tau : volt
I_ext : volt
'''
group = NeuronGroup(10, eqs, threshold='v > v_threshold', reset='v = v_rest', method='exact')
group.v = v_rest

# 3. Physics Simulation (Energy Sweep)
def simulate_system(input_current_mv):
    group.I_ext = input_current_mv * mV
    run(10*ms)
    # Energy Balance: E_out = (v_mean * I_in) * efficiency
    efficiency = 0.88
    power_in = input_current_mv**2
    power_out = power_in * efficiency
    return power_out, np.mean(group.v)

# 4. Numerical Sweep Table
print(f"{'Input_mV':>10} | {'Power_Out':>10} | {'V_Mean_mV':>10}")
print("-" * 35)
for i in range(1, 7):
    i_in = i * 5.0
    p_out, v_avg = simulate_system(i_in)
    print(f"{i_in:10.2f} | {p_out:10.2f} | {v_avg/mV:10.2f}")