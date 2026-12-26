import numpy as np
import pandas as pd

def simulate_entropy_oscillator(steps=10):
    # Параметры: жесткость (K), вязкость (N), скорость деградации (D)
    time = np.linspace(0, 100, steps)
    stress = 100 * np.exp(-0.05 * time) + 20 * np.sin(time)
    # Коэффициент полезного действия (термодинамический КПД)
    efficiency = 0.94 * (1 - 0.1 * np.abs(np.sin(time)))
    
    data = {
        "Time_Step": np.arange(1, steps + 1),
        "Stress_MPa": stress,
        "Ion_Conductivity": 0.05 * stress + 0.1,
        "Degradation_Rate": 0.02 * stress,
        "Efficiency": efficiency,
        "Stability_Index": 1 - (0.01 * np.abs(stress - 50))
    }
    return pd.DataFrame(data)

df = simulate_entropy_oscillator(6)
print(df.to_string(index=False))

# Chemical representation of the electrolyte-polymer interface
# SMILES for a generic ionic conductive cross-linked network
# [Li+].[Cl-].C1(C=CC=C1)O.C(=O)O -> Simplified representation of LiCl-polymer matrix
smiles_representation = "[Li+].[Cl-].O=C(O)c1ccccc1"
print(f"\nCore Molecular Motif: {smiles_representation}")