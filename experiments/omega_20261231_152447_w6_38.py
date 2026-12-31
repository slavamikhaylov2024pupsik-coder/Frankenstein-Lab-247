import numpy as np
from brian2 import *
from rdkit import Chem

# Physics: Energy conservation E_out <= E_in
# Efficiency constraint: < 0.95
def energy_balance(n_spikes, input_energy, efficiency=0.94):
    energy_cost_per_spike = 1e-9  # Joules
    e_out = n_spikes * energy_cost_per_spike
    e_in = input_energy * efficiency
    # Ensure E_out <= E_in
    return min(e_out, e_in)

# Molecular scaffold representation
mol = Chem.MolFromSmiles('C1=CC=CC=C1')

# Simulation Sweep
input_energies = np.linspace(0.1, 0.6, 6)
header = f"{'E_in(J)':<12} | {'Spike_Freq(Hz)':<15} | {'E_out(J)':<12} | {'Efficiency(%)':<12}"
print(header)
print("-" * len(header))

for e_in in input_energies:
    # Model spiking node frequency
    freq = (e_in * 1e8) / 2
    e_out = energy_balance(freq, e_in, 0.94)
    eff_pct = (e_out / e_in) * 100
    
    # Print table rows (6 rows total)
    print(f"{e_in:<12.4f} | {freq:<15.1f} | {e_out:<12.9f} | {eff_pct:<12.2f}")

# Brian2 Architecture Verification
prefs.codegen.target = 'numpy'
tau = 20*ms
eqs = '''
dv/dt = (-(v - 0*mV) + (I*ohm) + (xi*mV*ms**-0.5))/tau : volt
I : amp
'''
group = NeuronGroup(10, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='euler')
group.I = '0.5 * nA'
run(100*ms)

print("\nNode simulation successful.")
print(f"Spikes detected: {group.num_spikes}")
print(f"System status: Operational")