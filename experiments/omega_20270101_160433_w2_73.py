import numpy as np
import pandas as pd

def simulate_nio_oscillator(steps=1000, dt=0.1):
    """
    Simulation of an NIO cell: Energy-constrained spiking dynamics.
    V_m: Membrane potential (proxy for band-filling)
    D: Defect density (proxy for structural degradation/fluidity)
    """
    v_m = np.zeros(steps)
    d_density = np.zeros(steps)
    energy_out = np.zeros(steps)
    
    # Constants
    leak = 0.05
    threshold = 1.0
    degradation_coeff = 0.12 # Conversion factor of energy to lattice flux
    efficiency = 0.85 
    
    for t in range(1, steps):
        # Input current (stochastic)
        i_in = np.random.normal(0.2, 0.05)
        
        # Physics: Energy conservation E_out <= E_in
        # V_m change driven by current minus dissipation
        v_m[t] = v_m[t-1] + (i_in - leak * v_m[t-1]) * dt
        
        # Structural state: Fluidity increases with membrane stress
        d_density[t] = d_density[t-1] + (degradation_coeff * v_m[t] - 0.01) * dt
        
        # Energy output scaled by efficiency
        energy_out[t] = i_in * efficiency
        
        if v_m[t] > threshold:
            v_m[t] = 0.1 # Reset (spike)
            d_density[t] *= 0.95 # Self-healing cycle
            
    return pd.DataFrame({'V_m': v_m, 'Defect_D': d_density, 'E_in': 0.2, 'E_out': energy_out})

# Run simulation and print sweep table
data = simulate_nio_oscillator()
sweep_table = data.iloc[::150, :]
print("NIO Oscillatory Stability Sweep (Selected Steps):")
print(sweep_table.to_string())

# Validation check
assert (data['E_out'] <= 0.2).all(), "Energy conservation violation!"
assert (data['E_out'] / 0.2).mean() <= 0.95, "Efficiency limit exceeded!"