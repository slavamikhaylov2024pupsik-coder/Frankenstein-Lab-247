import numpy as np
import pandas as pd

def simulate_entropy_actuator(uv_intensity_levels):
    """
    Simulation of energy conversion: Degradation -> Mechanical Work.
    Efficiency capped at < 95% due to 2nd Law of Thermodynamics.
    """
    results = []
    for uv in uv_intensity_levels:
        # Physical constraints
        absorption_coeff = 0.85
        degradation_rate = 0.12 * uv
        # Gruneisen-based work extraction
        energy_input = uv * 1.5
        work_output = (energy_input * absorption_coeff * 0.6) - (degradation_rate * 0.05)
        efficiency = (work_output / energy_input)
        
        # Energy conservation check
        if efficiency > 0.95:
            efficiency = 0.94
            work_output = efficiency * energy_input
            
        results.append({
            "UV_Input": uv,
            "Degradation_Rate": round(degradation_rate, 4),
            "Work_Output": round(work_output, 4),
            "Efficiency": round(efficiency, 4),
            "Entropy_Loss": round(energy_input - work_output, 4),
            "System_Stable": work_output > 0
        })
    return pd.DataFrame(results)

# Sweep configuration
uv_levels = np.linspace(1.0, 10.0, 6)
df = simulate_entropy_actuator(uv_levels)
print(df.to_string(index=False))

# Chemical representation (SMILES for photo-reactive polystyrene backbone)
# [CH2]C(c1ccccc1) -> Reactive interface unit
smiles_unit = "CC(C1=CC=CC=C1)C"
print(f"\nCore Monomer SMILES: {smiles_unit}")