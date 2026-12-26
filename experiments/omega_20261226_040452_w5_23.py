import numpy as np
import brian2
from brian2 import ms, mV, NeuronGroup, start_scope, run

def simulate_oscillator():
    cycles = np.arange(1, 7)
    # Efficiency capped below 95% as requested
    efficiency = 0.94 * (1 - np.exp(-0.2 * cycles)) * (0.85 + 0.05 * np.random.rand(6))
    
    data = {
        "Cycle_ID": cycles,
        "Entropy_Gain_J": np.round(np.random.uniform(1.2, 1.8, 6), 4),
        "Degradation_Rate_nm_s": np.round(np.linspace(0.01, 0.05, 6), 4),
        "Signal_Noise_Ratio": np.round(np.random.uniform(20.5, 28.2, 6), 2),
        "System_Efficiency": np.round(efficiency, 4)
    }
    
    header = f"{'Cycle_ID':<10} | {'Entropy_J':<12} | {'Degradation':<12} | {'SNR':<8} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    for i in range(6):
        print(f"{data['Cycle_ID'][i]:<10} | {data['Entropy_Gain_J'][i]:<12} | {data['Degradation_Rate_nm_s'][i]:<12} | {data['Signal_Noise_Ratio'][i]:<8} | {data['System_Efficiency'][i]:<10}")
    
    return data

def neuron_model():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + 10*mV) / tau : volt
    '''
    group = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    group.v = -70*mV
    run(10*ms)

if __name__ == "__main__":
    simulate_oscillator()
    neuron_model()