import numpy as np
from brian2 import *

# Simulation of degradation-based neural firing
# Energy conservation: Efficiency < 95%
def simulate_dspi(load_cycles, degradation_rate):
    # Parameters
    time_steps = 1000
    efficiency = 0.85
    # I_in = Energy from degradation * efficiency
    # E_out = Firing rate * membrane potential cost
    input_current = np.array([load_cycles * degradation_rate * np.random.rand() * efficiency for _ in range(time_steps)])
    
    # LIF Neuron Model
    tau = 10*ms
    v_rest = 0*mV
    v_thresh = 15*mV
    
    v = 0*mV
    spikes = []
    energy_out = 0
    
    for i in range(time_steps):
        v += (-(v - v_rest) + input_current[i]) * (1/tau)
        if v >= v_thresh:
            spikes.append(1)
            v = v_rest
            energy_out += v_thresh # Energy consumed per spike
        else:
            spikes.append(0)
            
    return np.array(spikes), energy_out

# Numerical Sweep
print("Load | DegRate | Spikes | E_In(J) | E_Out(J) | Efficiency")
print("-" * 60)
for load in range(1, 7):
    degrate = 0.5 * load
    spikes, e_out = simulate_dspi(load, degrate)
    e_in = load * degrate * 1000 * 0.95 # Max theoretical input
    eff = (e_out / e_in) * 100 if e_in > 0 else 0
    print(f"{load:4} | {degrate:7.1f} | {sum(spikes):6} | {e_in:7.2f} | {e_out:7.2f} | {eff:9.2f}%")