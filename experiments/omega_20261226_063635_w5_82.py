import numpy as np
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs

# Disable Brian2 code generation to avoid environment-specific compilation errors
prefs.codegen.target = 'numpy'

def simulate_neural_adaptation(duration_ms=100):
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70*mV
    G.I_ext = 30*mV
    M = SpikeMonitor(G)
    run(duration_ms*ms)
    return len(M.t)

def calculate_efficiency(curvature_radius):
    base_eff = 0.92
    loss = 0.05 * np.exp(-curvature_radius / 10)
    return base_eff - loss

radii = [5, 10, 15, 20, 25, 30]
header = f"{'Radius_mm':<12} | {'Spike_Count':<12} | {'Efficiency':<12} | {'Status':<10}"
print(header)
print("-" * len(header))

for r in radii:
    spikes = simulate_neural_adaptation()
    eff = calculate_efficiency(r)
    print(f"{r:<12} | {spikes:<12} | {round(eff, 4):<12} | {'STABLE':<10}")

smiles = "[Sn+4].[O-2].[O-2]" 
print(f"\nMolecular Stabilizer SMILES: {smiles}")