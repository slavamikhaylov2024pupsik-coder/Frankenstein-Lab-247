import numpy as np
from brian2 import *

# Clear Brian2 state
defaultclock.dt = 0.1 * ms

# System parameters: optical pumping and silicon-nitride waveguide
# Energy balance: E_out <= E_in (efficiency ~82.2% accounting for mode conversion losses -0.85 dB)
input_power_mw = np.linspace(1.0, 6.0, 6) 
conversion_efficiency = 10**(-0.85 / 10)  # ~0.822 (-0.85 dB)

print("--- NUMERICAL SWEEP TABLE: OTNT CORE MECHANISM ---")
print(f"{'Input_P (mW)':<15} | {'Eff_Mod (%)':<15} | {'Effective_Out (mW)':<20} | {'Spike_Rate (Hz)'}")
print("-" * 75)

spike_rates = []
effective_outputs = []

for p_in in input_power_mw:
    p_eff = p_in * conversion_efficiency
    effective_outputs.append(p_eff)
    
    # Leaky Integrate-and-Fire neuron simulation under optical field influence
    tau = 10 * ms
    eqs = '''
    dv/dt = (-v + p_eff * 5.0 * mV) / tau : volt (unless refractory)
    '''
    
    reset = 'v = 0 * mV'
    threshold = 'v = 1.0 * mV'
    
    G = NeuronGroup(1, eqs, threshold=threshold, reset=reset, method='exact', refractory=2 * ms)
    G.v = 0 * mV
    
    mon = SpikeMonitor(G)
    run(100 * ms)
    
    rate = mon.num_spikes / (0.1 * second)
    spike_rates.append(float(rate))
    
    print(f"{p_in:<15.2f} | {conversion_efficiency*100:<15.1f} | {p_eff:<20.4f} | {rate:<15.1f}")

# Physical invariants validation
assert all(e <= p for e, p in zip(effective_outputs, input_power_mw)), "Violation: E_out > E_in"
assert conversion_efficiency < 0.95, "Violation: Efficiency exceeds 95% threshold"

print("-" * 75)
print(f"Max E_out/E_in ratio evaluated at: {conversion_efficiency * 100:.2f}%")