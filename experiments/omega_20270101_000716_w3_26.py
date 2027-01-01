import numpy as np
import pandas as pd

# Physical parameters for the degradation-harvesting cycle
# E_chem: Energy from polymer degradation (J)
# R_interface: Interface resistance (Ohm)
# C_mem: Membrane capacitance (F)
# V_bias: System potential (V)

def calculate_cycle_stability(degradation_rate, efficiency=0.85):
    # E_out = E_in * efficiency
    # E_in derived from polymer oxidation (D2)
    # Energy harvested proportional to interface reactivity
    e_in = degradation_rate * 0.05 
    e_out = e_in * efficiency
    stability = 1.0 - abs(e_in - e_out) / (e_in + 1e-9)
    return e_out, stability

data = []
for deg in np.linspace(0.1, 0.6, 6):
    energy, stab = calculate_cycle_stability(deg)
    data.append({
        "Degradation_Rate": round(deg, 2),
        "Harvested_Energy_J": round(energy, 4),
        "System_Stability_Idx": round(stab, 4),
        "Efficiency": 0.85
    })

df = pd.DataFrame(data)
print(df.to_string(index=False))

# Neural logic: Spiking response to interface degradation
def spiking_response(membrane_potential, degradation_noise):
    # Thresholding for domain shift (D3)
    threshold = 0.75
    spike = 1 if (membrane_potential + degradation_noise) > threshold else 0
    return spike

# Validation of conservation
total_input = df["Degradation_Rate"].sum()
total_output = df["Harvested_Energy_J"].sum()
assert total_output <= total_input, "Energy conservation violated"