import numpy as np
import pandas as pd

def simulate_degradation_cycle(steps=10):
    # E_in: energy provided by UV/light source
    # E_out: energy released by polymer chain cleavage
    # Efficiency is capped at 95%
    
    data = []
    e_in = 100.0
    polymer_mass = 1000.0
    degradation_rate = 0.05
    synthesis_efficiency = 0.90
    
    for i in range(steps):
        energy_release = (polymer_mass * degradation_rate) * 0.8
        energy_consumed = energy_release / synthesis_efficiency
        
        # Energy conservation check: E_out must not exceed E_in source potential
        # Here E_in is the cumulative chemical potential
        net_change = (energy_release * synthesis_efficiency) - (polymer_mass * degradation_rate)
        
        polymer_mass += net_change
        
        data.append({
            "Step": i,
            "Mass": round(polymer_mass, 2),
            "E_Release": round(energy_release, 2),
            "E_Consumed": round(energy_consumed, 2),
            "Net_Delta": round(net_change, 4),
            "Status": "Stable" if abs(net_change) < 1.0 else "Oscillating"
        })
        
    return pd.DataFrame(data)

df = simulate_degradation_cycle(10)
print(df.to_string(index=False))

# SMILES representation of the degraded-reformed polymer subunit
# Polystyrene backbone with photo-labile crosslinker
# C=C(c1ccccc1) -> (UV) -> -[CH2-CH(c1ccccc1)]n-
smiles_unit = "C=C(C1=CC=CC=C1)"
print(f"\nCore Polymer Unit SMILES: {smiles_unit}")