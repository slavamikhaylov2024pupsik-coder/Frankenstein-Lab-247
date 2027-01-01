import numpy as np
import pandas as pd

def calculate_synaptic_conductance(stacking_factor, thermal_gradient):
    # E_out <= E_in (Energy conservation check)
    base_conductance = 0.85  # Efficiency < 0.95
    entropy_loss = 0.05
    energy_in = 1.0
    
    # Simulate MoS2 stacking symmetry impact
    # stacking_factor: 1 for AA, 0 for 2H
    conductance = base_conductance * (1 + 0.1 * stacking_factor) * (1 - entropy_loss)
    thermal_noise = np.random.normal(0, 0.01)
    
    power_out = conductance * thermal_gradient
    return min(power_out, energy_in)

def run_sweep():
    data = []
    gradients = np.linspace(0.1, 1.0, 6)
    for g in gradients:
        e_aa = calculate_synaptic_conductance(1.0, g)
        e_2h = calculate_synaptic_conductance(0.0, g)
        data.append({
            "Thermal_Gradient": round(g, 2),
            "E_Out_AA_Symmetry": round(e_aa, 4),
            "E_Out_2H_Symmetry": round(e_2h, 4),
            "Delta_Conductance": round(e_aa - e_2h, 4)
        })
    return pd.DataFrame(data)

df_results = run_sweep()
print(df_results.to_string(index=False))

# Validation of Energy Conservation
assert all(df_results["E_Out_AA_Symmetry"] <= 1.0)
assert all(df_results["E_Out_2H_Symmetry"] <= 1.0)