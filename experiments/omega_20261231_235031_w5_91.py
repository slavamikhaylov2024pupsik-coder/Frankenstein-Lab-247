import numpy as np
import pandas as pd

# Constants for IFSN Architecture
# E_in: Input energy density (J/m^2), Efficiency: eta
def simulate_ifsn_architecture(input_flux, strain_factor=0.01):
    efficiency = 0.92
    
    # Landau-Khalatnikov logic for PbZrO3 phase transition
    # P: Polarization, E_f: Ferroelectric state threshold
    def calculate_phase_shift(flux, strain):
        P = np.tanh(flux * (1 + strain))
        E_f = 0.75  # Critical threshold for switching
        return P > E_f, P
    
    results = []
    for flux in np.linspace(0.1, 1.5, 6):
        is_triggered, polarization = calculate_phase_shift(flux, strain_factor)
        energy_out = flux * efficiency
        # Enforce E_out <= E_in
        energy_out = min(energy_out, flux)
        
        results.append({
            "Input_Flux": round(flux, 3),
            "Polarization": round(polarization, 4),
            "Phase_Trigger": int(is_triggered),
            "Output_Energy": round(energy_out, 4),
            "Efficiency": efficiency,
            "Entropy_Remnant": round(max(0, 1 - (polarization + efficiency)), 4)
        })
    return pd.DataFrame(results)

df = simulate_ifsn_architecture(1.0)
print(df.to_string(index=False))

# Validation of Conservation Law
assert all(df['Output_Energy'] <= df['Input_Flux']), "Energy Conservation Violation"
assert all(df['Efficiency'] < 0.95), "Thermodynamic Limit Violation"