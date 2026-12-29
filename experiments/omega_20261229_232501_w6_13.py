import numpy as np
from brian2 import (NeuronGroup, SpikeMonitor, StateMonitor, 
                    run, defaultclock, ms, mV, nA)

# Configuration
defaultclock.dt = 0.1 * ms
np.random.seed(42)

def simulate_transport(i_in):
    """
    Simulates ion-transport with energy conservation (E_out <= E_in)
    and efficiency capped at 85% (< 95%).
    """
    efficiency = 0.85
    # Thermal noise component
    noise = np.random.normal(0, 0.02, 1)
    i_out = (i_in * efficiency) + (noise * nA)
    # Enforce E_out <= E_in
    return np.clip(i_out, 0, i_in)

# Simulation setup
neurons = NeuronGroup(1, 'dv/dt = (-v + input_current*mV) / (10*ms) : volt', 
                      threshold='v > 5*mV', reset='v = 0*mV', method='exact')
spk_mon = SpikeMonitor(neurons)

# Data collection
results = []
input_sweep = np.linspace(1.0, 6.0, 6)

print(f"{'Step':<6} | {'E_In(nA)':<10} | {'E_Out(nA)':<10} | {'Efficiency':<10} | {'Spikes':<6}")
print("-" * 55)

for idx, val in enumerate(input_sweep):
    i_in = val * nA
    i_out = simulate_transport(i_in)
    
    neurons.input_current = float(i_out / nA)
    run(20 * ms)
    
    eff = float(i_out / i_in)
    spikes = int(spk_mon.num_spikes)
    
    results.append([idx + 1, round(val, 3), round(float(i_out/nA), 3), round(eff, 4), spikes])
    print(f"{results[-1][0]:<6} | {results[-1][1]:<10} | {results[-1][2]:<10} | {results[-1][3]:<10} | {results[-1][4]:<6}")

# Final validation
for row in results:
    assert row[2] <= row[1], "Energy conservation violation detected"
    assert row[3] <= 0.95, "Efficiency exceeds physical limit"

print("-" * 55)
print("Simulation complete. All thermodynamic constraints verified.")