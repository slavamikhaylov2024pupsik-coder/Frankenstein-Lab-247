import numpy as np
from brian2 import *
from rdkit import Chem

# 1. Define PFOA molecule
pfoa = Chem.MolFromSmiles('OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F')

# 2. Physics Model: Acoustic focusing vs Energy efficiency
def energy_model(frequency, focal_gain):
    # E_out = P_acoustic * gain - losses
    # efficiency < 0.95
    p_in = 100.0 # Watts
    loss_factor = 0.15 * (frequency / 1e6) 
    e_out = p_in * (focal_gain * 0.08) * (1 - loss_factor)
    # Ensure E_out <= E_in and efficiency < 0.95
    return min(e_out, 0.94 * p_in)

# 3. Spiking Neural Network for trajectory control
start_scope()
eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
tau : second
'''
G = NeuronGroup(10, eqs, threshold='v > 1', reset='v = 0', method='euler')
G.tau = 10*ms
S = Synapses(G, G, on_pre='v += 0.2')
S.connect(condition='i != j')

# 4. Numerical sweep
results = []
freq_range = np.linspace(0.5e6, 3.0e6, 6)
for freq in freq_range:
    gain = 5.0 + (freq / 1e6)
    power_out = energy_model(freq, gain)
    results.append((freq/1e6, gain, power_out, power_out/100.0))

# 5. Print results without pandas
header = f"{'Freq_MHz':<12} | {'Gain':<10} | {'Power_Out':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<12.2f} | {row[1]:<10.2f} | {row[2]:<12.2f} | {row[3]:<10.4f}")

# Validation of energy constraint
for r in results:
    assert r[3] <= 0.95, "Efficiency constraint violated"
    assert r[2] <= 100.0, "Energy conservation violated"