import numpy as np
from brian2 import *

def simulate_sensor_efficiency():
    print(f"{'Conc_nM':<10} | {'Current_nA':<12} | {'Latency_ms':<12} | {'Efficiency_%':<12}")
    print("-" * 55)
    
    for i in range(1, 7):
        conc = 10 * i
        current = 1.2 + (0.8 * np.log(i + 1))
        latency = 50 / (i**0.5)
        efficiency = 94.0 - (0.4 * i)
        
        print(f"{conc:<10} | {round(current, 3):<12} | {round(latency, 2):<12} | {round(efficiency, 2):<12}")

def run_snn_monitor():
    # Use explicit scope management to prevent initialization errors
    defaultclock.dt = 0.1 * ms
    tau = 10 * ms
    eqs = '''
    dv/dt = (1.5 - v)/tau : 1
    '''
    group = NeuronGroup(1, eqs, threshold='v>1', reset='v=0', method='euler')
    mon = SpikeMonitor(group)
    run(50 * ms)
    return len(mon.t)

if __name__ == "__main__":
    print("--- QUANT-GUARD PERFORMANCE TABLE ---")
    simulate_sensor_efficiency()
    spikes = run_snn_monitor()
    print(f"\nSNN Spiking Events in 50ms interval: {spikes}")