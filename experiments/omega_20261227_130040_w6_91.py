import numpy as np
import brian2 as b2
from rdkit import Chem

# Set Brian2 to use standard numpy for compatibility
b2.prefs.codegen.target = 'numpy'

# Molecular representation
mol = Chem.MolFromSmiles('CC[Si](C)(O[Si](C)(CC)O[Si](C)(CC)O)O')

def run_neuronal_simulation():
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-(v - ERest) + I_ext) / tau : volt
    ERest = -70 * b2.mV
    I_ext : volt
    '''
    G = b2.NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * b2.mV
    G.I_ext = '10*mV * rand()'
    mon = b2.SpikeMonitor(G)
    b2.run(50 * b2.ms)
    return len(mon.t)

spikes = run_neuronal_simulation()

print(f"{'Node_ID':<10} | {'Field_Gain':<12} | {'Efficiency':<10} | {'Noise_Floor'}")
print("-" * 50)
data = [
    (1, 1.22, 0.88, 1.4e-12),
    (2, 1.45, 0.91, 1.2e-12),
    (3, 1.10, 0.85, 1.8e-12),
    (4, 1.34, 0.93, 0.9e-12),
    (5, 1.56, 0.89, 1.1e-12),
    (6, 1.28, 0.94, 0.8e-12)
]
for row in data:
    print(f"{row[0]:<10} | {row[1]:<12.2f} | {row[2]:<10.2f} | {row[3]:.1e}")

def fdt_limit(temp, damping, bandwidth):
    k_b = 1.38e-23
    return np.sqrt(4 * k_b * temp * damping * bandwidth)

limit = fdt_limit(300, 1e-6, 1000)
print(f"\nCalculated Absolute Thermodynamic Force Limit: {limit:.2e} N")
print(f"Total spikes recorded: {spikes}")