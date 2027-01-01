import numpy as np
from brian2 import *
from scipy.constants import k_B, mu_0
import networkx as nx

# --- 1. Physics & Thermodynamics Simulation (FeRh Phase Transition & Energy Balance) ---
def run_physics_sweep():
    temperatures = np.linspace(300.0, 400.0, 8)  # K
    e_in_list = []
    e_out_list = []
    efficiency_list = []
    
    # Material parameters for FeRh
    T_c = 375.0  # AFM-FM transition temperature (K)
    heat_capacity = 450.0  # J/(kg*K)
    mass = 1e-6  # kg
    
    print("--- Numerical Sweep Table: FeRh Metamaterial Audit Unit ---")
    print(f"{'T (K)':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Eff (%)':<10}")
    print("-" * 46)
    
    for T in temperatures:
        # Input energy via laser/EUV pulse and thermal bath
        delta_T = max(0.0, T - 300.0)
        e_in = mass * heat_capacity * delta_T + 0.05  # Joules
        
        # Phase transition efficiency factor (sigmoid around T_c)
        transition_factor = 1.0 / (1.0 + np.exp(-(T - T_c) / 5.0))
        
        # Output magnetic/optical energy (strict energy conservation: E_out <= E_in)
        e_out = e_in * 0.90 * transition_factor
        efficiency = (e_out / e_in) * 100.0 if e_in > 0 else 0.0
        # Cap efficiency strictly below 95%
        if efficiency > 94.9:
            efficiency = 94.9
            e_out = e_in * 0.949
            
        e_in_list.append(e_in)
        e_out_list.append(e_out)
        efficiency_list.append(efficiency)
        
        print(f"{T:<10.2f} | {e_in:<10.4f} | {e_out:<10.4f} | {efficiency:<10.2f}")
        
    return temperatures, e_in_list, e_out_list, efficiency_list

# --- 2. Spiking Neural Architecture (Brian2 Audit Network) ---
def run_spiking_network():
    start_scope()
    
    # Define a small spiking neural network for audit control
    tau = 10 * ms
    eqs = '''
    dv/dt = (I - v) / tau : 1
    I : 1
    '''
    
    G = NeuronGroup(10, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
    G.v = 'rand()'
    G.I = 'rand() * 1.5'
    
    # Synapses representing audit feedback loops
    S = Synapses(G, G, 'w : 1', on_pre='v += w')
    S.connect(p=0.3)
    S.w = 'rand() * 0.2'
    
    # Monitor
    spikemon = SpikeMonitor(G)
    rate_mon = PopulationRateMonitor(G)
    
    run(50 * ms)
    return rate_mon.t/ms, rate_mon.rate/Hz

if __name__ == '__main__':
    temps, e_in, e_out, eff = run_physics_sweep()
    t_arr, rate_arr = run_spiking_network()
    print("\nSpiking network simulation completed successfully. Mean firing rate: %.2f Hz" % np.mean(rate_arr))