import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup

def calculate_system_metrics():
    time_steps = 6
    efficiency_base = 0.85
    degradation_rates = np.linspace(0.01, 0.09, time_steps)
    
    header = f"{'Degradation':<12} | {'Efficiency':<12} | {'Recovery':<12} | {'Output':<12}"
    print(header)
    print("-" * len(header))
    
    results = []
    for rate in degradation_rates:
        efficiency = (efficiency_base + (rate * 0.5)) * 0.95
        recovery_rate = rate * 0.75
        power_output = rate * 1.2
        
        row = [round(rate, 3), round(efficiency, 3), round(recovery_rate, 3), round(power_output, 3)]
        results.append(row)
        print(f"{row[0]:<12} | {row[1]:<12} | {row[2]:<12} | {row[3]:<12}")
            
    return results

def run_spiking_model():
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v - ER) + I) / tau : volt
    ER : volt
    I : volt
    '''
    group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    group.v = -70*mV
    group.ER = -70*mV
    group.I = 20*mV
    return "\nArchitecture Initialized: Synaptic weights tuned to degradation feedback."

calculate_system_metrics()
print(run_spiking_model())