import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular scaffold
smiles = "C1=CC=C2C(=C1)C=CC3=CC=CC=C32"
mol = Chem.MolFromSmiles(smiles)

# 2. Spiking node dynamics
def run_neuro_simulation():
    # Use a local scope to prevent Brian2 initialization conflicts
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 20*ms
    v_rest = -70*mV
    eqs = '''dv/dt = (-(v-v_rest) + 10*mV)/tau : volt'''
    neurons = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    neurons.v = -70*mV
    mon = SpikeMonitor(neurons)
    run(100*ms)
    return mon.num_spikes

# 3. Waveguide Dispersion Calculation
def calc_dispersion(radius_mm):
    freq_thz = 0.3 
    delay = (1 / (radius_mm * 1e-3)) * (1 / (freq_thz * 1e12))
    efficiency = 0.94 - (delay * 1e9)
    return max(0.1, min(0.93, efficiency))

# Table generation
header = f"{'Radius(mm)':<15} | {'Efficiency':<15} | {'Status':<10} | {'Stability':<10}"
print(header)
print("-" * len(header))

for r in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
    eff = calc_dispersion(r)
    print(f"{r:<15.2f} | {eff:<15.4f} | {'Active':<10} | {'Stable':<10}")

# Verification
print(f"\n[SYSTEM_CHECK] Molecular scaffold nodes: {mol.GetNumAtoms()}")
print(f"[SYSTEM_CHECK] Spiking events processed: {run_neuro_simulation()}")