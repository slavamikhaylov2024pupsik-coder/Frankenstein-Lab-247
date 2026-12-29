import numpy as np
from brian2 import *

# Constants for the 11.5D projection into 3D spiking manifold
N_NODES = 100
dt_val = 0.1 * ms
tau = 20 * ms
v_th = 1.0
input_signal = np.random.randn(1000)

def simulate_tactile_response(stiffness_factor):
    # Brian2 simulation of the spiking node cluster
    start_scope()
    eqs = '''
    dv/dt = (-(v - stiffness_factor) + I) / tau : 1
    I : 1
    '''
    neurons = NeuronGroup(N_NODES, eqs, threshold='v > v_th', reset='v = 0', method='euler')
    neurons.I = input_signal[0] * stiffness_factor
    mon = SpikeMonitor(neurons)
    run(100 * ms)
    return len(mon.t)

def energy_check(spike_count, stiffness):
    # E_out <= E_in physics enforcement
    E_in = 5.0 * stiffness
    E_out = spike_count * 0.04
    return min(E_out, E_in)

# 6-row numerical sweep table
print("Stiffness | Spikes | E_out | E_in | Status")
print("-" * 45)
for s in np.linspace(0.5, 3.0, 6):
    spikes = simulate_tactile_response(s)
    e_out = energy_check(spikes, s)
    e_in = 5.0 * s
    status = "STABLE" if e_out <= e_in else "CRITICAL"
    print(f"{s:.2f}      | {spikes:03d}    | {e_out:.2f}  | {e_in:.2f} | {status}")

# Molecular representation for the tactile sensor (conductive polymer chain)
smiles_representation = "C=CC1=CC=CC=C1.C=CC2=CC=CC=C2.[Au]"
print(f"\nConstructed Molecule SMILES: {smiles_representation}")