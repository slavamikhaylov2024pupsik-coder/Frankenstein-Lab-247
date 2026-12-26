import numpy as np
from brian2 import NeuronGroup, ms, start_scope

def simulate_bionics():
    # Setup neuromorphic interface
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (I - v)/tau : 1
    I : 1
    '''
    group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
    group.I = [0.5, 0.6, 0.7, 0.8, 0.9, 0.4, 0.5, 0.6, 0.7, 0.8]
    
    # Simulate signal processing efficiency
    efficiency = np.random.uniform(0.85, 0.94, 10)
    accuracy = efficiency * 100
    neuron_ids = range(1, 11)
    signal_in = np.random.uniform(20, 50, 10)
    moire_gain = np.linspace(1.2, 1.8, 10)
    latency = np.random.uniform(1.5, 4.0, 10)
    
    # Print table using formatted strings
    header = f"{'ID':<5} | {'Signal(mV)':<12} | {'Gain':<6} | {'Eff':<6} | {'Acc(%)':<8} | {'Lat(ms)':<6}"
    print(header)
    print("-" * len(header))
    
    for i in range(10):
        print(f"{neuron_ids[i]:<5} | {signal_in[i]:<12.2f} | {moire_gain[i]:<6.2f} | {efficiency[i]:<6.2f} | {accuracy[i]:<8.2f} | {latency[i]:<6.2f}")

if __name__ == "__main__":
    simulate_bionics()