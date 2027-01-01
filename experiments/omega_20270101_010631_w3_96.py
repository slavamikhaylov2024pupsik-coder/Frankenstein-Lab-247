import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from brian2 import (
    NeuronGroup, SpikeMonitor, StateMonitor, Network, 
    prefs, defaultclock, ms
)

prefs.codegen.target = 'numpy'
defaultclock.dt = 0.1 * ms

def oscillator_hydra_network_simulation():
    max_efficiency = 0.90
    input_power_sweep = np.linspace(1.0, 6.0, 6)
    
    print("--- Multiverse Arbitrage: SOTMM Sweep Table ---")
    print(f"{'Input_P (W)':<12} | {'Res_Temp (K)':<12} | {'Spike_Rate (Hz)':<15} | {'E_Out (W)':<12} | {'Valid_State':<12}")
    print("-" * 70)

    for p_in in input_power_sweep:
        def hydra_dynamics(t, y):
            x, r = y
            threshold_modulation = 1.0 - 0.2 * r
            dx_dt = threshold_modulation * x - x**3 + 0.1 * p_in
            dr_dt = 0.5 * (x**2 - r)
            return [dx_dt, dr_dt]

        sol = solve_ivp(hydra_dynamics, [0, 10], [0.1, 0.0], t_eval=np.linspace(0, 10, 100))
        x_final, r_final = sol.y[0, -1], sol.y[1, -1]
        
        e_out = min(p_in * max_efficiency, float(np.abs(x_final) * 0.8 + r_final * 0.2))
        
        tau = 10 * ms
        v_thresh = 1.0 - 0.05 * r_final
        
        group = NeuronGroup(10, 'dv/dt = (-v + r_drive) / tau : 1 (unless refractory)', 
                            threshold=f'v > {v_thresh}', reset='v = 0.0', 
                            refractory=2*ms, method='exact')
        group.r_drive = float(r_final * p_in * 0.1)
        
        mon = SpikeMonitor(group)
        net = Network(group, mon)
        net.run(50 * ms)
        
        spike_rate = float(mon.num_spikes / (10 * 0.05))
        reservoir_temp_k = float(300.0 + r_final * 25.0)
        
        valid_state = "OPERATIONAL" if e_out <= (p_in * max_efficiency + 1e-9) else "CRITICAL"

        print(f"{p_in:<12.2f} | {reservoir_temp_k:<12.2f} | {spike_rate:<15.2f} | {e_out:<12.2f} | {valid_state:<12}")

if __name__ == "__main__":
    oscillator_hydra_network_simulation()