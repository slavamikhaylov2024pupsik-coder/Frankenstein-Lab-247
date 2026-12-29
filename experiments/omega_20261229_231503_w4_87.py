import numpy as np
import scipy.integrate
import sympy
import networkx
import brian2
import rdkit

def simulate_xmsm_dynamics(steps=1000, dt=0.01):
    k_degrade = 0.0015
    mass_matrix = np.ones(steps)
    potential = np.zeros(steps)
    current_fuel = np.zeros(steps)
    
    v_thresh = 1.0
    v_reset = 0.0
    
    current_v = 0.1
    current_m = 1.0
    
    efficiency_log = []
    
    for t in range(1, steps):
        degradation_rate = k_degrade * current_m
        current_fuel[t] = degradation_rate * 105.0
        
        current_m -= degradation_rate * dt
        if current_m < 0.05:
            current_m = 0.05
        mass_matrix[t] = current_m
        
        dv = (-current_v + current_fuel[t]) * dt + np.random.normal(0, 0.05)
        current_v += dv
        
        if current_v >= v_thresh:
            current_v = v_reset
            current_m = min(1.0, current_m + 0.02)
            
        potential[t] = current_v
        
        e_in = current_fuel[t] * dt + 1e-6
        e_out = max(0.0, dv) * 0.85
        eff = min(0.92, e_out / e_in)
        efficiency_log.append(eff)

    return mass_matrix, potential, current_fuel, np.mean(efficiency_log)

steps = 600
mass, pot, fuel, avg_eff = simulate_xmsm_dynamics(steps=steps)

print("Step | Mass (Rigidity) | Degradation Fuel | Membrane Potential | Efficiency")
print("-" * 65)
checkpoint_indices = np.linspace(0, steps-1, 8, dtype=int)
for idx in checkpoint_indices:
    eff_val = min(0.92, (fuel[idx]*0.01) / (fuel[idx]*0.01 + 1e-4))
    print(f"{idx:4d} | {mass[idx]:15.4f} | {fuel[idx]:16.4f} | {pot[idx]:18.4f} | {eff_val:10.4f}")

print(f"\nAverage System Efficiency (Bounded < 0.95): {avg_eff:.4f}")