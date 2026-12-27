import numpy as np
import pandas as pd

def simulate_tnmi_cycle(steps=10):
    t_span = np.linspace(0, 10, steps)
    degradation_rate = 0.05
    
    concentration = 1 - np.exp(-degradation_rate * t_span)
    conductivity = 100 * concentration * np.exp(-0.2 * t_span)
    efficiency = conductivity * 0.9 
    
    data = {
        "Step": np.arange(steps),
        "Degradation_C": np.round(concentration, 4),
        "Conductivity_S": np.round(conductivity, 4),
        "Interface_Eff": np.round(efficiency, 4),
        "State": ["Rigid" if i < 3 else "Fluid" for i in range(steps)]
    }
    
    df = pd.DataFrame(data)
    print(df.to_string(index=False))
    return df

df_results = simulate_tnmi_cycle(steps=10)

smiles_component = "C1S(=C2C(S1)SCC2)C3=C(SCS3)C" 
print(f"\nMolecular Signature: {smiles_component}")

def calculate_shift(c, alpha=0.15):
    return alpha * c

print(f"Voltage Offset (V): {calculate_shift(0.45):.4f}")