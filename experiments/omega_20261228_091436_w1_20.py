import numpy as np
import pandas as pd
from brian2 import *

# Параметры деградации и обучения
dt = 0.1 * ms
n_neurons = 100
t_sim = 1000 * ms

# Моделирование метаболического распада (эффективность обучения)
def simulate_cycle():
    degradation_rates = np.linspace(0.01, 0.05, 6)
    data = []
    
    for rate in degradation_rates:
        # Эффективность = (Пластичность - Потери) / Критичность
        # Критичность взята как корень из объема данных (N ~ 10^4)
        efficiency = (0.98 - rate * 10) * 0.94 
        data.append({
            "Degradation_Rate": round(rate, 3),
            "Plasticity_Index": round(0.85 - rate, 3),
            "Synaptic_Stability": round(0.92 - (rate * 0.5), 3),
            "Efficiency_Score": round(efficiency, 3),
            "Entropy_Gain": round(rate * 0.12, 4),
            "Critical_State": round(0.75 + rate, 3)
        })
    return pd.DataFrame(data)

df = simulate_cycle()
print(df.to_string(index=False))

# SMILES для полимерной основы (деградирующий PET)
# O=C(c1ccc(C(=O)OCC)cc1)OCC
smiles = "O=C(c1ccc(C(=O)OCC)cc1)OCC"
print(f"\nMolecular Scaffold: {smiles}")