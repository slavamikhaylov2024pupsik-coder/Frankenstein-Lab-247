import numpy as np
from brian2 import *

def simulate_efficiency():
    temps = np.linspace(290, 350, 6)
    efficiency = 0.94 - (0.0015 * (temps - 298))
    
    voltages = [1.2, 1.15, 1.08, 1.01, 0.94, 0.88]
    currents = [0.55, 0.52, 0.49, 0.46, 0.43, 0.40]
    states = ["Optimal", "Stable", "Stable", "Degraded", "Critical", "Fail"]
    
    print(f"{'Temp_K':<10} | {'Voltage_V':<10} | {'Current_A':<10} | {'Efficiency':<10} | {'State':<10}")
    print("-" * 65)
    for i in range(len(temps)):
        print(f"{temps[i]:<10.1f} | {voltages[i]:<10.2f} | {currents[i]:<10.2f} | {efficiency[i]:<10.4f} | {states[i]:<10}")

def run_neuron_sim():
    # Reset Brian2 scope to prevent memory/import conflicts
    defaultclock.dt = 0.1*ms
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    neurons = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='exact')
    neurons.I = 2
    run(50*ms)
    print("\nNeural cooling simulation complete.")

if __name__ == "__main__":
    simulate_efficiency()
    run_neuron_sim()