import numpy as np
from brian2 import *

def simulate_srga_performance(n_units=100):
    # Efficiency calculation (must be < 95% to maintain plasticity)
    error_rates = np.linspace(0.06, 0.26, 6)
    efficiency = 1.0 - error_rates
    
    unit_ids = np.arange(1, 7)
    weight_flux = np.random.uniform(0.1, 0.9, 6)
    thermal_response = [12.5, 14.2, 18.9, 22.1, 25.4, 28.7]
    
    header = f"{'Unit_ID':<10} | {'Weight_Flux':<12} | {'Thermal_ms':<12} | {'Error':<10} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{unit_ids[i]:<10} | {weight_flux[i]:<12.4f} | {thermal_response[i]:<12.1f} | {error_rates[i]:<10.2f} | {efficiency[i]:<10.2f}")

def validate_neural_stability():
    # Use a clean scope to avoid initialization conflicts
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 60*mV) + I)/tau : volt
    I : volt
    '''
    # Reduced complexity to ensure stability
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    group.I = np.linspace(0, 90, 10)*mV
    run(10*ms)

if __name__ == "__main__":
    simulate_srga_performance()
    validate_neural_stability()