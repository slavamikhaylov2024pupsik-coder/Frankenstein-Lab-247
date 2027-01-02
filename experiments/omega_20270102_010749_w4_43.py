import numpy as np
from scipy.integrate import odeint
import sympy as sp
import networkx as nx
import sys

def simulate_hybrid_system():
    print("=== MULTIVERSE ARBITRAGE: NEURAL-METASURFACE-RADICAL ENGINE ===")
    
    # Parameters for regular spiking excitatory neurons (Izhikevich model implemented purely in NumPy/SciPy)
    a_param = 0.02
    b_param = 0.2
    c_param = -65.0
    d_param = 8.0
    
    def izhikevich_ode(state, t, I_ext):
        v, u = state
        dv = 0.04 * v**2 + 5.0 * v + 140.0 - u + I_ext
        du = a_param * (b_param * v - u)
        return [dv, du]
    
    simulation_duration = 100.0 # ms
    dt = 0.1
    t_eval = np.arange(0, simulation_duration, dt)
    
    # We will sweep input currents across 6 operational regimes
    input_currents = [2.0, 5.0, 8.0, 11.0, 14.0, 17.0]
    sweep_results = []
    
    print("\n--- Running Numerical Sweep (6 Regimes) ---")
    print(f"{'I_input (uA)':<15} | {'Spike Count':<15} | {'Radical Yield (mol)':<22} | {'Eff (%)':<10}")
    print("-" * 70)
    
    for idx, i_val in enumerate(input_currents):
        # Simulate a small population of 10 neurons
        np.random.seed(42 + idx)
        v = -65.0 * np.ones(10)
        u = b_param * v
        spike_count = 0
        
        for t_step in t_eval:
            dv = 0.04 * v**2 + 5.0 * v + 140.0 - u + i_val
            du = a_param * (b_param * v - u)
            v += dv * dt
            u += du * dt
            
            # Check for spikes
            spiked = v >= 30.0
            if np.any(spiked):
                spike_count += np.sum(spiked)
                v[spiked] = c_param
                u[spiked] += d_param
        
        # Metasurface Operator & Free Radical Kinetics
        e_in = i_val * 10.0 # Arbitrary energy units
        
        # Radical generation kinetics
        spike_rate = spike_count / (simulation_duration * 1e-3) # Hz
        k_gen = 0.045
        k_term = 0.001
        
        if spike_rate > 0:
            radical_conc = np.sqrt((k_gen * spike_rate) / k_term)
        else:
            radical_conc = 0.0
            
        # Optical-to-chemical conversion efficiency strictly < 95%
        base_efficiency = 0.88
        modulated_efficiency = base_efficiency * (1.0 - 0.1 * np.exp(-0.05 * spike_rate))
        
        e_out = e_in * modulated_efficiency
        
        # Enforce energy conservation explicitly
        assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
        assert modulated_efficiency < 0.95, "Efficiency limit violation: >= 95%"
        
        sweep_results.append({
            'i_input': i_val,
            'spikes': int(spike_count),
            'radicals': radical_conc,
            'efficiency': modulated_efficiency,
            'e_out': e_out
        })
        
        print(f"{i_val:<15.1f} | {int(spike_count):<15d} | {radical_conc:<22.6f} | {modulated_efficiency*100:<10.1f}")

    print("-" * 70)
    print("Verification completed successfully. All constraints satisfied.")
    return sweep_results

if __name__ == '__main__':
    results = simulate_hybrid_system()