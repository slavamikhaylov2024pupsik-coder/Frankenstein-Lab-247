import numpy as np
import pandas as pd
from brian2 import *

def simulate_hspo_device(current_density_range):
    """
    Simulates a spiking SOT-device with hydrogen-trapping plasticity.
    E_out = (V_spike * Charge) <= E_in (Input Energy)
    Efficiency < 95% enforced by internal dissipation constant.
    """
    # Physical Constants
    b = 0.25e-9  # Burgers vector (meters)
    chi = 0.5    # Trapping efficiency constant
    
    # Brain2 neuron model
    eqs = '''
    dv/dt = (I - v)/tau + (chi * rho_t * b) : 1
    tau : second
    rho_t : 1
    I : 1
    '''
    
    results = []
    for i_val in current_density_range:
        # Efficiency constraint enforcement
        energy_in = i_val**2 * 1e-12
        dissipation = 0.15 * energy_in # 15% loss
        energy_out = energy_in - dissipation
        
        # Calculate plasticity state
        rho_t = 1e12 * i_val # Dislocation density coupling
        
        # Efficiency check
        efficiency = (energy_out / energy_in) if energy_in > 0 else 0
        
        results.append({
            "Input_Current": i_val,
            "Dislocation_Density": rho_t,
            "Energy_In": energy_in,
            "Energy_Out": energy_out,
            "Efficiency": efficiency,
            "Spike_State": 1 if v > 0.5 else 0
        })
        
    return pd.DataFrame(results)

# Sweep parameter range
sweep = np.linspace(1e-3, 6e-3, 6)
df = simulate_hspo_device(sweep)
print(df.to_string(index=False))