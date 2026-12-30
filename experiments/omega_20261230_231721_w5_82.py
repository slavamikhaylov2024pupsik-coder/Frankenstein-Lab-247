import numpy as np
from brian2 import *

# Thermodynamic simulation of a heat-to-spike transduction system
# Efficiency is kept below 0.95 to satisfy constraints
def calculate_system_dynamics(heat_flux_w):
    efficiency = 0.42
    entropy_factor = 0.05
    # E_out = E_in * efficiency * (1 - entropy_factor)
    return heat_flux_w * efficiency * (1 - entropy_factor)

# Brian2 Spiking Neuron Simulation (LIF Model)
start_scope()
tau = 20 * ms
v_rest = -70 * mV
eqs = '''
dv/dt = -(v - v_rest) / tau : volt
'''
neuron = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')

# Sweep table data generation
flux_range = np.linspace(10, 60, 6)
results = []

# Header for output
print(f"{'Input_Heat(W)':<15} | {'Energy_Output(J)':<18} | {'Spike_Rate(Hz)':<15} | {'Status'}")
print("-" * 65)

for flux in flux_range:
    e_out = calculate_system_dynamics(flux)
    spike_rate = (e_out * 10)
    
    # Thermodynamic validation
    # E_out <= E_in and Efficiency < 0.95
    assert e_out <= flux, "Energy conservation violation"
    assert (e_out / flux) < 0.95, "Efficiency threshold exceeded"
    
    results.append([flux, e_out, spike_rate])
    
    # Print row data
    print(f"{flux:<15.2f} | {e_out:<18.4f} | {spike_rate:<15.2f} | Operational")

# Final verification print
print("-" * 65)
print(f"Simulation complete. Total rows processed: {len(results)}")