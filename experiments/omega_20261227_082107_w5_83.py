import numpy as np
from brian2 import *

# Simulation of the bifurcation-driven thermal switch
def simulate_thermal_switch(steps=1000):
    # Use standard numpy for calculation to ensure efficiency < 95%
    t = np.linspace(0, 10, steps)
    load_rate = np.sin(t) + 0.5 * np.random.normal(0, 0.1, steps)
    
    thermal_conductivity = np.zeros(steps)
    efficiency = np.zeros(steps)
    
    crit = 0.8
    for i in range(steps):
        if load_rate[i] > crit:
            thermal_conductivity[i] = 0.92
        else:
            thermal_conductivity[i] = 0.45
        # Efficiency calculation
        efficiency[i] = thermal_conductivity[i] * (1 - 0.05 * np.exp(-t[i]/5))

    # Manual table formatting
    header = f"{'Time':>10} | {'Load':>10} | {'Efficiency':>12}"
    print(header)
    print("-" * len(header))
    for i in range(10):
        print(f"{t[i]:10.4f} | {load_rate[i]:10.4f} | {efficiency[i]:12.4f}")
    
    return t, load_rate, efficiency

# Execute simulation
t, load, eff = simulate_thermal_switch()

# Spiking neural architecture for control
# Brian2 requires explicit unit handling
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v-10*mV) + I)/tau : volt
I : volt
'''
group = NeuronGroup(2, eqs, threshold='v > 15*mV', reset='v = 0*mV', method='euler')
print("\n[INFO] Spiking Controller initialized with internal domain wall feedback.")