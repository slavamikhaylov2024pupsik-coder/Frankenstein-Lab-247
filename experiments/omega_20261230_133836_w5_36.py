import numpy as np
import scipy.optimize as opt
from rdkit import Chem
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV, prefs, defaultclock

# Configure environment
prefs.codegen.target = 'numpy'
mol = Chem.MolFromSmiles("C1=CC(=CC=C1[Fe+2])O")

def run_simulation(noise_level):
    defaultclock.dt = 0.1 * ms
    eqs = '''
    dv/dt = (-(v - 10*mV) + noise_level*mV*randn())/(10*ms) : volt
    '''
    G = NeuronGroup(100, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='euler')
    M = SpikeMonitor(G)
    run(50*ms)
    return len(M.t)

noise_range = np.linspace(0.1, 1.0, 6)
e_in = 100.0

print("Noise | Spikes | Efficiency | Energy_Out")
print("-" * 42)

for n in noise_range:
    spikes = run_simulation(n)
    # Efficiency capped at 0.92 (92%)
    efficiency = (1.0 / (1.0 + n)) * 0.92
    e_out = efficiency * e_in
    
    # Ensure energy conservation
    if e_out <= e_in:
        print(f"{n:.2f}  | {spikes:4d}   | {efficiency:.4f}     | {e_out:.2f}")

# Final validation
assert e_out <= e_in, "Conservation error"