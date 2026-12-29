import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope, run

def calculate_system_metrics():
    pollutant_density = np.linspace(0.1, 5.0, 6)
    beta = 783.0
    k_factor = 12.5 
    efficiency = (beta * np.log1p(pollutant_density)) / (1000 * k_factor / 10)
    
    pollutant_levels = pollutant_density
    hbt_gains = [beta] * 6
    degradation_rates = np.sqrt(pollutant_density) * 0.045
    system_efficiencies = np.clip(efficiency * 100, 0, 94.9)
    
    header = f"{'Pollutant_mg':<15} | {'Beta':<10} | {'Degradation':<12} | {'Efficiency_%':<10}"
    print(header)
    print("-" * len(header))
    for i in range(len(pollutant_levels)):
        print(f"{pollutant_levels[i]:<15.2f} | {hbt_gains[i]:<10.1f} | {degradation_rates[i]:<12.4f} | {system_efficiencies[i]:<10.2f}")

def simulate_neural_control():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-10*mV) + I)/tau : volt
    I : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > 20*mV', reset='v = 0*mV', method='exact')
    G.v = 0*mV
    G.I = 50*mV
    run(20*ms)

if __name__ == "__main__":
    calculate_system_metrics()
    simulate_neural_control()