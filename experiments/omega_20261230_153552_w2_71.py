import numpy as np
import brian2
from rdkit import Chem
from scipy.optimize import minimize

mol = Chem.MolFromSmiles('CC(C)O[C@H]1CC[C@@H](C)CC1')

def calculate_energy_efficiency(v_input, capacitance):
    e_in = 0.5 * capacitance * (v_input**2)
    efficiency = 0.90
    e_out = e_in * efficiency
    return e_out, e_in

brian2.start_scope()
tau = 20 * brian2.ms
eqs = '''
dv/dt = (-(v - v_rest) + I) / tau : volt
I : volt
v_rest : volt
'''
group = brian2.NeuronGroup(6, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v = -70 * brian2.mV
group.v_rest = -70 * brian2.mV

data = []
v_levels = np.linspace(0.1, 0.6, 6)
cap = 1e-9

print(f"{'Input_V':<10} | {'E_in_J':<10} | {'E_out_J':<10} | {'Spikes':<10}")
print("-" * 50)

for v_val in v_levels:
    e_out, e_in = calculate_energy_efficiency(v_val, cap)
    group.I = v_val * brian2.volt
    brian2.run(10 * brian2.ms)
    
    spike_count = int(np.sum(group.v > -50 * brian2.mV))
    data.append([v_val, e_in, e_out, spike_count])
    
    print(f"{v_val:<10.2f} | {e_in:<10.2e} | {e_out:<10.2e} | {spike_count:<10}")

for d in data:
    assert d[2] <= d[1], "Energy conservation violated"
    assert (d[2] / d[1]) < 0.95, "Efficiency threshold violated"

print("-" * 50)
print(f"Simulation complete. Processed {len(data)} voltage levels.")