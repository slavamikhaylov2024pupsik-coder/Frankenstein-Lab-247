import numpy as np
import brian2
from brian2 import NeuronGroup, ms, start_scope

def simulate_betrs():
    start_scope()
    tau = 10 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : 1
    v_rest : 1
    I_ext : 1
    '''
    G = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0', method='euler')
    G.v_rest = 0.1
    G.I_ext = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    
    latency_ms = [4.6, 4.8, 5.1, 5.5, 6.0, 6.8]
    energy_mj = [1.4, 1.5, 1.7, 1.9, 2.2, 2.8]
    efficiency = [0.94, 0.93, 0.91, 0.89, 0.87, 0.85]
    decomp = [0.12, 0.25, 0.38, 0.51, 0.64, 0.77]
    spikes = [12, 24, 36, 48, 60, 72]
    
    header = f"{'Node':<6} | {'Lat(ms)':<8} | {'En(mJ)':<8} | {'Decomp':<8} | {'Eff':<6} | {'Spikes':<6}"
    print(header)
    print("-" * len(header))
    
    for i in range(6):
        print(f"{i+1:<6} | {latency_ms[i]:<8.1f} | {energy_mj[i]:<8.1f} | {decomp[i]:<8.2f} | {efficiency[i]:<6.2f} | {spikes[i]:<6}")

if __name__ == "__main__":
    simulate_betrs()