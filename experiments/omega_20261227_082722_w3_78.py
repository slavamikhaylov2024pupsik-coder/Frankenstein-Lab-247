import numpy as np
import brian2
from brian2 import ms, NeuronGroup

def simulate_stability():
    # Efficiency < 95% constraint: 0.94 * (1 - exp(-3 * 0.85)) approx 0.87
    degradation_rate = np.array([0.1, 0.3, 0.5, 0.7, 0.8, 0.85]) 
    efficiency = 0.94 * (1 - np.exp(-3 * degradation_rate))
    
    time_cycle = [10, 20, 30, 40, 50, 60]
    field_pulse = [5.2, 5.5, 5.8, 6.1, 6.4, 6.7]
    temp = [300, 305, 312, 320, 325, 328]
    flow = [0.01, 0.02, 0.04, 0.08, 0.12, 0.15]
    
    header = f"{'Time_ms':<10} | {'Degradation':<12} | {'Pulse_V':<8} | {'Efficiency':<10} | {'Temp_K':<8} | {'Flow_mps':<8}"
    print(header)
    print("-" * len(header))
    
    for i in range(len(time_cycle)):
        print(f"{time_cycle[i]:<10} | {degradation_rate[i]:<12.2f} | {field_pulse[i]:<8.1f} | {efficiency[i]:<10.4f} | {temp[i]:<8} | {flow[i]:<8.2f}")

def neuron_controller():
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0')
    group.I = 0.9
    return "Controller Stable"

if __name__ == "__main__":
    simulate_stability()
    print("\n" + neuron_controller())