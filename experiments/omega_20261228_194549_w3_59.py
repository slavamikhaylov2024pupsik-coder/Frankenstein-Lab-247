import numpy as np
from brian2 import *

# Simulate NV-center signal transduction efficiency
def calculate_efficiency(fluence, strain):
    base_sensitivity = 0.88
    entropy_loss = np.log1p(fluence * 1e-18) * 0.02
    signal_decay = np.exp(-strain * 0.15)
    return base_sensitivity - entropy_loss - signal_decay

# Brian2 Spiking Neural Architecture
def run_neuro_model():
    # Use a simple integrate-and-fire model
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - (-70*mV)) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(2, eqs, threshold='v>-50*mV', reset='v=-70*mV', method='euler')
    group.I = [10, 12] * mV
    run(10*ms)
    return True

fluences = [1e9, 1e11, 1e13, 1e15, 1e16, 1e17]
strains = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5]

print(f"{'Fluence':<15} | {'Strain':<10} | {'Efficiency':<12} | {'Status'}")
print("-" * 55)

for f, s in zip(fluences, strains):
    eff = calculate_efficiency(f, s)
    status = "STABLE" if eff < 0.95 else "UNSTABLE"
    print(f"{f:<15.0e} | {s:<10.2f} | {eff:<12.4f} | {status}")

run_neuro_model()

formula = "NV_center_response = f(E_lattice, Delta_strain)"
print(f"\nCore Physics: {formula}")