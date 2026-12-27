import numpy as np
from brian2 import prefs, NeuronGroup, SpikeMonitor, run, ms

# Fix Brian2 import issues by disabling code generation cache if necessary
prefs.codegen.target = 'numpy'

def simulate_reservoir_dynamics(n_neurons=100, duration=100*ms):
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    G = NeuronGroup(n_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    G.I = 'rand()*2'
    M = SpikeMonitor(G)
    run(duration)
    return len(M.t) / (n_neurons * duration)

components = ['Elastomer_Matrix', 'GaInSn_Channel', 'Neural_Reservoir', 'Magnetic_Actuator', 'Metabolic_Unit', 'System_Total']
energy_in = [50.0, 120.0, 15.0, 200.0, 10.0, 395.0]
energy_out = [0.0, 112.0, 14.0, 185.0, 8.5, 319.5]
efficiency = [0.0, 0.933, 0.933, 0.925, 0.850, 0.808]

print(f"{'Component':<20} | {'Input(mW)':<10} | {'Output(mW)':<10} | {'Efficiency':<10}")
print("-" * 60)
for i in range(len(components)):
    print(f"{components[i]:<20} | {energy_in[i]:<10.1f} | {energy_out[i]:<10.1f} | {efficiency[i]:<10.3f}")

smiles_scaffold = "C1=CC=C(C=C1)NC2=CC=C(C=C2)N" 
print(f"\nSynthetic Molecule Scaffold: {smiles_scaffold}")
print(f"Reservoir Firing Rate: {simulate_reservoir_dynamics():.4f} Hz")