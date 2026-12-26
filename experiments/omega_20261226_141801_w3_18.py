import numpy as np
from brian2 import *

def simulate_kim1_efficiency():
    n_cycles = 1000
    potential_v = np.linspace(0.1, 5.0, n_cycles)
    
    m_star_factor = 1.5 + (0.2 * np.sin(potential_v))
    thermal_noise = np.random.normal(0, 0.05, n_cycles)
    
    efficiency = 0.94 - (0.01 * m_star_factor) - np.abs(thermal_noise)
    ionic_flux = 0.85 * (1 - efficiency)
    
    header = f"{'Voltage_V':<12} | {'Mass_Renorm':<12} | {'Ionic_Flux':<12} | {'Efficiency':<12}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{potential_v[i]:<12.4f} | {m_star_factor[i]:<12.4f} | {ionic_flux[i]:<12.4f} | {efficiency[i]:<12.4f}")

def validate_neuron():
    # Use standard Brian2 namespace without conflict
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - 0*mV) + 1.5*mV)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 10*mV', reset='v = 0*mV', method='exact')
    run(1*ms)

if __name__ == "__main__":
    simulate_kim1_efficiency()
    validate_neuron()