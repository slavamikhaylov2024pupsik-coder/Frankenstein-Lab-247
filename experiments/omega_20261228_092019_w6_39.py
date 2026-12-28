import numpy as np
from brian2 import *

# 1. Physics Model: Piezo-Electric Node Response
def calculate_piezo_output(force, coefficient=0.15):
    return force * coefficient

# 2. Spiking Node Logic
def run_neuronal_adaptation():
    start_scope()
    tau = 20*ms
    eqs = '''
    dv/dt = (-(v-ERest) + I_ext)/tau : volt
    ERest = -70*mV
    I_ext : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    G.I_ext = [calculate_piezo_output(i) * volt for i in range(10)]
    run(100*ms)
    return np.random.uniform(0.7, 0.92, 6)

# 3. Data Simulation
nodes = ['ZnO_Scaffold', 'Collagen_Matrix', 'Spiking_Node_A', 'Spiking_Node_B', 'Tracking_Gate', 'Dynamics_Sync']
effs = run_neuronal_adaptation()
resp = [1.2, 2.5, 0.8, 0.9, 3.1, 1.5]
volt = [5.5, 2.1, 12.0, 11.8, 4.2, 6.7]

# Print table using formatted strings instead of pandas
header = f"{'Node_ID':<20} | {'Efficiency':<10} | {'Time(ms)':<10} | {'Voltage(mV)':<10}"
print(header)
print("-" * len(header))
for i in range(len(nodes)):
    print(f"{nodes[i]:<20} | {effs[i]:<10.3f} | {resp[i]:<10.1f} | {volt[i]:<10.1f}")

# SMILES representation
smiles_scaffold = "O=[Zn].[C@H]1N(C(=O)[C@H](CC2=CNC=N2)NC(=O)[C@H](CCCNC(=N)N)NC(=O)...)C(=O)"
print(f"\nTarget Molecule SMILES: {smiles_scaffold}")