import numpy as np
import pandas as pd

def simulate_system_efficiency(input_power_mw, modulation_freq_hz):
    """
    Simulate energy efficiency of the hybrid Plasmonic-EPR sensor.
    Efficiency capped at 0.95 (Thermodynamic limit of coupling).
    E_out = E_in * (eta_plasma * eta_coupling * eta_thermal)
    """
    # Constants
    eta_plasma = 0.92
    eta_coupling = 0.88
    eta_thermal = 0.99
    
    # Conservation of Energy constraint
    max_efficiency = 0.95
    base_eff = eta_plasma * eta_coupling * eta_thermal
    
    # Modulation factor (mechanical disk noise influence)
    noise_factor = 1.0 - (modulation_freq_hz * 1e-9) 
    
    efficiency = min(base_eff * noise_factor, max_efficiency)
    output_power = input_power_mw * efficiency
    
    return efficiency, output_power

# Numerical Sweep Table
data = []
for p in [10, 20, 30, 40, 50, 60]:
    for f in [1e6, 2e6, 3e6, 4e6, 5e6, 6e6]:
        eff, out = simulate_system_efficiency(p, f)
        data.append([p, f, round(eff, 4), round(out, 4)])

df = pd.DataFrame(data, columns=['Input_mW', 'Freq_Hz', 'Efficiency', 'Output_mW'])
print(df.head(6).to_string(index=False))

# Chemical structure for sensor interface (Gold/Polymer complex)
# SMILES representation of the sensing substrate functional group
# Using RDKit-compatible string for sensing moiety
sensing_moiré = "C1=CC=C(C=C1)S[Au]" 
print(f"\nSensing Interface Moiety: {sensing_moiré}")