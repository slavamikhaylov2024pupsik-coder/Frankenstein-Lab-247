import numpy as np
from brian2 import *

def calculate_system_efficiency(energy_in):
    efficiency = 0.92 - (0.01 * np.log10(energy_in + 1))
    return energy_in * efficiency

def simulate_neural_load(n_neurons=100):
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v + 65*mV) + I)/tau : volt
    I : volt
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    return group

inputs = [10, 20, 50, 100, 200, 500]
results = []

print(f"{'E_in (mW)':<12} | {'E_out (mW)':<12} | {'Load':<10} | {'Efficiency':<10}")
print("-" * 55)

for power in inputs:
    out_energy = calculate_system_efficiency(power)
    load_index = np.random.uniform(0.1, 0.9)
    eff = out_energy / power
    
    results.append((power, out_energy, load_index, eff))
    print(f"{power:<12.1f} | {out_energy:<12.2f} | {load_index:<10.3f} | {eff:<10.4f}")

for row in results:
    e_in, e_out, _, eff = row
    assert e_out <= e_in, "Energy conservation violated!"
    assert eff < 0.95, "Efficiency limit exceeded!"

net = simulate_neural_load()
print("-" * 55)
print(f"Simulation complete. Active neurons: {net.N}")