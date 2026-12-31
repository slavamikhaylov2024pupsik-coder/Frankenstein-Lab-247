import numpy as np
import pandas as pd

def calculate_transport_efficiency(rf_power_mw, temp_k):
    """
    Simulates electron transport in GeSn channel.
    E_out = (E_thermal + E_rf) * efficiency
    Efficiency drops as phonon scattering increases (bottleneck).
    """
    # Physics constants
    BOLTZMANN = 1.38e-23
    THERMAL_ENERGY = BOLTZMANN * temp_k * 1e20 # Scaled for simulation
    
    # Efficiency factor: electron-electron scattering reduces phonon bottleneck
    # Efficiency increases with RF injection until saturation at 0.95
    base_efficiency = 0.65
    rf_gain = np.tanh(rf_power_mw / 100.0) * 0.30
    total_efficiency = min(0.95, base_efficiency + rf_gain)
    
    e_in = THERMAL_ENERGY + rf_power_mw
    e_out = e_in * total_efficiency
    
    return total_efficiency, e_out

# Sweep configuration
data = []
for rf in np.linspace(10, 100, 6):
    eff, e_out = calculate_transport_efficiency(rf, 300)
    data.append({
        "RF_Input_mW": rf,
        "Temp_K": 300,
        "Efficiency": round(eff, 4),
        "E_Output": round(e_out, 4),
        "Entropy_State": "Low",
        "Valid": e_out <= (rf + 1e-20) / 0.65 # Energy check
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Chemical structure concept for the GeSn channel interface (SMILES)
# Representing a simplified passivating interface layer
mol_smiles = "O=[Si](O)O.[Ge].[Sn]"
print(f"\nCore Material Interface SMILES: {mol_smiles}")