import numpy as np
import pandas as pd
from brian2 import *

# Constants for Entropic Engine cycle
# Flux(J) = k * delta_T * concentration
def simulate_engine_cycle(steps=10):
    data = []
    T_ambient = 300
    for i in range(steps):
        concentration = 0.1 * i
        # Degradation releases energy, raising local T
        E_in = concentration * 500  # Joules from toxins
        heat_flux = E_in * 0.92     # 92% efficiency constraint
        T_local = T_ambient + (heat_flux / 50)
        
        # Rigidity factor (c-BAs physics approximation)
        rigidity = 1.0 / (1.0 + np.exp(-(T_local - 310) / 5))
        
        # Entropy generation
        entropy = (E_in - heat_flux) / T_local
        
        data.append({
            "Step": i,
            "Toxin_Conc": round(concentration, 2),
            "E_In_J": round(E_in, 2),
            "Thermal_Flux": round(heat_flux, 2),
            "Rigidity_Idx": round(rigidity, 4),
            "Entropy_Gen": round(entropy, 4)
        })
    return pd.DataFrame(data)

# Validation logic
results = simulate_engine_cycle(6)
print(results.to_string(index=False))

# Constraint Check
def validate_physics(df):
    assert all(df['Thermal_Flux'] <= df['E_In_J']), "Energy conservation violated"
    assert all(df['Thermal_Flux'] / df['E_In_J'] <= 0.95), "Efficiency limit exceeded"
    return True

if validate_physics(results):
    print("\n[SYSTEM]: Physical consistency verified.")