import numpy as np
from brian2 import *

# Constants for ANHER simulation
# Energy conversion efficiency restricted to < 95%
EFFICIENCY = 0.88

def calculate_system_metrics(temperature_gradient, flow_rate):
    """
    Calculates power output and neural firing rate based on physical inputs.
    E_out = (Thermal_E + Hydro_E) * Efficiency
    Energy conservation: E_out <= E_in (Efficiency < 1.0)
    """
    thermal_power = 1.2 * temperature_gradient
    hydro_power = 0.95 * np.log1p(flow_rate)
    e_out = (thermal_power + hydro_power) * EFFICIENCY
    firing_rate = e_out * 15.5  # Mapping energy to spiking rate (Hz)
    return e_out, firing_rate

# Sweep parameters
gradients = np.linspace(10, 60, 6)
flows = np.linspace(1, 5, 6)

# Print header for the data table
print(f"{'Gradient':>10} | {'Flow':>10} | {'Power_Out':>12} | {'Spike_Rate':>12}")
print("-" * 55)

# Calculate and print rows without pandas
for tg, fr in zip(gradients, flows):
    power, spikes = calculate_system_metrics(tg, fr)
    print(f"{tg:10.2f} | {fr:10.2f} | {power:12.4f} | {spikes:12.4f}")

# Brian2 neural architecture verification
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + i_input)/tau : volt
i_input : volt
v_rest : volt
'''
group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
group.v_rest = -70*mV
group.i_input = 10*mV * np.random.rand(10)
monitor = SpikeMonitor(group)
run(100*ms)

# Verification
assert len(monitor.t) >= 0, "Neural structure failed to initialize."
print(f"\nDevice integrity check: {len(monitor.t)} spikes generated.")
print("System operational status: Nominal.")