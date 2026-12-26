import numpy as np
import pandas as pd
from brian2 import *

# Параметры системы: деградация и регенерация
cycles = 100
degradation_rate = 0.082  # Efficiency loss factor
recovery_rate = 0.94     # Recovery efficiency
time_steps = np.arange(cycles)

# Моделирование стабильности цикла (параконсистентное равновесие)
energy_input = 100.0
system_state = []
for t in time_steps:
    energy_input = (energy_input * recovery_rate) - (energy_input * degradation_rate)
    system_state.append(energy_input)

# Генерация таблицы параметров
df = pd.DataFrame({
    'Cycle_ID': time_steps[::20],
    'Polymer_Density': [np.exp(-0.02 * t) * 100 for t in time_steps[::20]],
    'Flux_Efficiency': [94.0 - (t * 0.15) for t in time_steps[::20]],
    'Degradation_Index': [0.05 + (t * 0.001) for t in time_steps[::20]],
    'Neural_Spike_Freq': [20 + (t * 0.5) for t in time_steps[::20]],
    'Entropy_State': [0.12 * t for t in time_steps[::20]]
})

print(df.to_string(index=False))

# Спецификация молекулы (SMILES для функционализированного стирола)
# C1=CC=C(C=C1)C=C (Styrene core with degradation trigger)
smiles_core = "C=CC1=CC=CC=C1"
print(f"\nCore Molecular Base (SMILES): {smiles_core}")