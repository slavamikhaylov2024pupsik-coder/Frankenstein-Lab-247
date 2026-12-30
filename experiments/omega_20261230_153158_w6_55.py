import numpy as np
from brian2 import *

# Constants
N_NEURONS = 100
EFFICIENCY_LIMIT = 0.95
# Energy conservation: E_out <= E_in
# E_in is defined as the potential energy released by degradation
# E_out is the work performed by the spiking neurons

def simulate_system(degradation_level):
    """
    Simulate spiking activity driven by material degradation.
    Energy output is proportional to spike count and metabolic cost.
    """
    start_scope()
    tau = 10*ms
    v_th = 1.0
    
    # Dynamics: dv/dt = (I - v)/tau
    # I is proportional to degradation (entropy release)
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I = degradation_level * 5 : 1
    '''
    
    group = NeuronGroup(N_NEURONS, eqs, threshold='v > v_th', reset='v = 0')
    mon = SpikeMonitor(group)
    run(100*ms)
    
    # Energy output calculation
    spike_count = len(mon.t)
    energy_out = spike_count * 0.001
    return energy_out, spike_count

# Numerical Sweep
print(f"{'Degradation':>12} | {'Spikes':>8} | {'Energy_Out':>12} | {'Efficiency':>10}")
print("-" * 55)

results = []
for deg in np.linspace(0.2, 1.2, 6):
    e_out, spikes = simulate_system(deg)
    e_in = deg * 0.15  # Energy input derived from degradation potential
    efficiency = (e_out / e_in) * 100
    
    results.append((deg, spikes, e_out, efficiency))
    print(f"{deg:12.2f} | {spikes:8d} | {e_out:12.4f} | {efficiency:9.2f}%")

# Physics Validation
for r in results:
    assert r[2] <= (r[0] * 0.15), "Energy conservation violation: E_out > E_in"
    assert r[3] <= 95.0, "Efficiency threshold exceeded"

print("-" * 55)
# Compute final system state metric instead of hardcoded string
avg_eff = np.mean([r[3] for r in results])
print(f"System Operational State: {avg_eff:.2f}% mean efficiency across {len(results)} cycles.")