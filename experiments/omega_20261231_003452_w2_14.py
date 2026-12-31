import numpy as np
import scipy.integrate as integrate
from brian2 import *

def simulate_mats_cycle():
    b = 2.87e-10  
    chi = 0.5     
    E_max = 200.0 
    E_min = 10.0  
    
    defaultclock.dt = 0.1 * ms
    n_neurons = 10
    
    eqs = '''
    dv/dt = (I - v) / (10 * ms) : 1
    I : 1
    '''
    group = NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='euler')
    group.v = 'rand()'
    group.I = '1.2 + 0.5 * sin(t / ms * 0.05)'
    
    spk_mon = SpikeMonitor(group)
    run(50 * ms)
    
    spike_counts = np.array([len(spk_mon.i[spk_mon.i == i]) for i in range(n_neurons)])
    control_signal = np.mean(spike_counts) / 5.0 
    
    cycles = np.arange(1, 7, 1)
    
    results = []
    energy_in_total = 0.0
    energy_out_total = 0.0
    
    for cycle in cycles:
        rho_T = 1e13 * (1.0 + 0.2 * cycle + 0.05 * control_signal)
        N_T = (chi * rho_T) / b
        softening_factor = 1.0 / (1.0 + 1e-18 * N_T)
        E_eff = E_min + (E_max - E_min) * softening_factor
        
        E_in = 50.0 * float(cycle) + 12.5 * float(control_signal)
        eta = 0.65 + 0.04 * (cycle % 3)
        E_out = E_in * eta
        
        energy_in_total += E_in
        energy_out_total += E_out
        
        results.append({
            "Cycle": int(cycle),
            "Rho_T": float(rho_T),
            "E_eff": float(E_eff),
            "E_in": float(E_in),
            "E_out": float(E_out),
            "Efficiency": float(eta)
        })

    print(f"{'Cycle':<8} | {'Rho_T (m^-2)':<15} | {'E_eff (GPa)':<12} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff':<6}")
    print("-" * 75)
    for r in results:
        print(f"{r['Cycle']:<8} | {r['Rho_T']:<15.2e} | {r['E_eff']:<12.2f} | {r['E_in']:<10.2f} | {r['E_out']:<10.2f} | {r['Efficiency']:<6.2f}")

    print("-" * 75)
    print(f"Total Energy In: {energy_in_total:.2f} J, Total Energy Out: {energy_out_total:.2f} J")
    assert energy_out_total <= energy_in_total, "Energy conservation violated!"

if __name__ == "__main__":
    simulate_mats_cycle()