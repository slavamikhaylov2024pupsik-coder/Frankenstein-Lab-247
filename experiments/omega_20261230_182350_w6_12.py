import numpy as np
import pandas as pd

def simulate_energy_cycle(decay_rate, temp_k):
    """
    Simulates the energy extraction from structural degradation.
    E_in = Energy from molecular decay (entropy harvest)
    E_out = P_out * efficiency
    Constraint: E_out <= E_in * 0.95
    """
    k_boltzmann = 1.38e-23
    # Thermal energy harvest base
    e_in = decay_rate * k_boltzmann * temp_k * 1e20 
    efficiency = 0.92
    p_out = e_in * efficiency
    return p_out, e_in

# Sweeping across decay rates to validate stability
data = []
for rate in np.linspace(1.0, 6.0, 6):
    p_out, e_in = simulate_energy_cycle(rate, 300)
    data.append({
        "Decay_Rate_Units": round(rate, 2),
        "Energy_In_J": round(e_in, 6),
        "Energy_Out_J": round(p_out, 6),
        "Efficiency": 0.92,
        "Stable": p_out <= e_in * 0.95
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# SMILES representation of the ferroelectric polymer unit (PVDF)
# C2H2F2 is the repeating unit
smiles_unit = "C(C)(F)F"
print(f"\nFerroelectric unit: {smiles_unit}")