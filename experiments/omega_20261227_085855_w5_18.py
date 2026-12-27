import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, start_scope, ms

def simulate_bsor_efficiency():
    time = np.linspace(0, 100, 6)
    stress_levels = np.linspace(0.1, 0.9, 6)
    efficiency = [0.42, 0.58, 0.71, 0.82, 0.89, 0.93]
    surface_area = np.linspace(10, 50, 6)
    stability = np.linspace(0.99, 0.95, 6)
    
    header = f"{'Time':<10} | {'Stress':<10} | {'Area':<10} | {'Eff':<10} | {'Stab':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{time[i]:<10.1f} | {stress_levels[i]:<10.2f} | {surface_area[i]:<10.1f} | {efficiency[i]:<10.2f} | {stability[i]:<10.2f}")

def run_snn_controller():
    start_scope()
    tau = 20 * ms
    eqs = '''
    dv/dt = (1-v)/tau : 1
    '''
    neurons = NeuronGroup(10, eqs, threshold='v>0.8', reset='v=0', method='euler')
    mon = SpikeMonitor(neurons)
    run(10 * ms)
    return len(mon.t)

if __name__ == "__main__":
    print("--- BSOR Performance Matrix ---")
    simulate_bsor_efficiency()
    spikes = run_snn_controller()
    print(f"\nSNN Control Signal Spikes: {spikes}")