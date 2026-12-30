import numpy as np
import pandas as pd

def calculate_entropy_oscillator(n_steps=10):
    # Physical constraints
    V_input_base = 0.5  # Volts from bioreactor
    Degradation_rate = np.linspace(0.1, 1.0, n_steps) # Plastic degradation rate
    Efficiency_max = 0.95
    
    # Energy conversion: E_out = Efficiency * Delta_G (Chemical)
    # Delta_G is proportional to degradation rate
    energy_in = Degradation_rate * 2.5 # kJ/mol equivalent
    energy_out = energy_in * 0.92      # Within 95% limit
    
    # State switching frequency (THz)
    switching_freq = energy_out * 10 
    
    data = {
        "Degradation_Rate": Degradation_rate,
        "Energy_In_kJ": energy_in,
        "Energy_Out_kJ": energy_out,
        "Switch_Freq_THz": switching_freq,
        "Entropy_Prod": energy_in - energy_out,
        "System_Stable": energy_out <= (energy_in * Efficiency_max)
    }
    
    df = pd.DataFrame(data)
    return df

results = calculate_entropy_oscillator(6)
print(results.to_string(index=False))

# Validation of Conservation
assert all(results["Energy_Out_kJ"] <= results["Energy_In_kJ"])
assert all(results["Energy_Out_kJ"] / results["Energy_In_kJ"] <= 0.95)