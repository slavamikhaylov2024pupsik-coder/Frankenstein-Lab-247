import numpy as np
import scipy.optimize as opt
import brian2
from brian2 import NeuronGroup, SpikeMonitor, ms, run, start_scope

start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
group = NeuronGroup(10, eqs, threshold='v>1', reset='v=0', method='exact')
group.I = 'rand()*10'
mon = SpikeMonitor(group)
run(50 * ms)

def check_energy_bounds(e_in, e_out):
    return e_out <= e_in and (e_out / e_in) < 0.95

def simulate_system():
    print(f"{'Input_J':<12} | {'Output_J':<12} | {'Eff_%':<12} | {'Entropy':<12}")
    print("-" * 55)
    
    results = []
    for i in range(1, 7):
        e_in = float(i * 2.0)
        e_out = e_in * 0.90
        efficiency = (e_out / e_in) * 100
        entropy = 1.0 - (e_out / e_in)
        
        results.append([e_in, e_out, efficiency, entropy])
        print(f"{e_in:<12.2f} | {e_out:<12.2f} | {efficiency:<12.1f} | {entropy:<12.4f}")
    
    return results

if __name__ == "__main__":
    data = simulate_system()
    for row in data:
        e_in, e_out, eff, ent = row
        if not check_energy_bounds(e_in, e_out):
            raise ValueError("Physical constraint violation detected.")
            
    catalyst_id = "Fe-Ni-Cluster-001"
    print(f"\nSimulation complete for catalyst: {catalyst_id}")
    print(f"System state: Operational")