import numpy as np
import pandas as pd

# Constants for energetic cycle: E_out = (Degradation_Energy * Efficiency) - Activation_Loss
def simulate_cycle(polymer_mass, intensity):
    efficiency = 0.82  # Must be < 0.95
    degradation_constant = 0.15
    energy_density = 45.0  # MJ/kg for typical polymer
    
    # E_out Calculation
    e_out = (polymer_mass * degradation_constant * energy_density * efficiency) - (intensity * 0.5)
    e_in = (polymer_mass * degradation_constant * energy_density)
    
    return e_out, e_in

def run_analysis():
    data = []
    mass_levels = np.linspace(10, 100, 6)
    intensity = 5.0
    
    for m in mass_levels:
        eo, ei = simulate_cycle(m, intensity)
        # Verify Energy Conservation
        if eo <= ei:
            status = "STABLE"
        else:
            status = "VIOLATION"
        
        data.append({
            "Mass_kg": round(m, 2),
            "E_Input_MJ": round(ei, 2),
            "E_Output_MJ": round(eo, 2),
            "Efficiency": round(eo/ei, 2),
            "Status": status
        })
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))

if __name__ == "__main__":
    # S(C1H2C1H2)n - Polyethylene model representation
    smiles_pattern = "C1(C)CCCCC1" 
    run_analysis()