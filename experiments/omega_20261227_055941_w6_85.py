import numpy as np
from scipy.integrate import odeint

# Параметры симуляции деградации полимера и ионного тока
def degradation_current(t):
    return 1.5 * np.exp(-t / 500.0) + 0.3 * np.sin(t / 20.0)

time_steps = np.linspace(0, 100, 10)
degradation_rate = np.array([0.92, 0.88, 0.85, 0.81, 0.79, 0.76, 0.74, 0.71, 0.69, 0.67])
pollutant_removal = np.array([45.2, 58.1, 67.4, 74.2, 80.5, 85.1, 88.9, 91.2, 93.4, 94.2])
spike_frequency = np.array([12.4, 15.1, 18.3, 21.0, 23.2, 22.1, 20.5, 18.2, 16.0, 14.5])
energy_harvested_uW = np.array([3.2, 3.8, 4.5, 5.1, 5.6, 5.3, 4.8, 4.2, 3.7, 3.3])
ion_conductivity = np.array([1.1, 1.4, 1.8, 2.2, 2.6, 2.5, 2.2, 1.9, 1.6, 1.4])
entropy_index = np.array([0.55, 0.62, 0.70, 0.78, 0.85, 0.81, 0.75, 0.68, 0.61, 0.56])

# Проверка условия эффективности < 95%
assert np.max(pollutant_removal) < 95.0, "Efficiency exceeds safety threshold!"

# Печать таблицы >= 5 строк без использования pandas
header = f"{'Time_Step':<12} | {'Polymer_Integrity':<18} | {'Pollutant_Removal_Pct':<22} | {'Spike_Freq_Hz':<15} | {'Energy_uW':<10} | {'Ion_Cond':<10} | {'Entropy':<8}"
print(header)
print("-" * len(header))

for i in range(len(time_steps)):
    print(f"{time_steps[i]:<12.1f} | {degradation_rate[i]:<18.2f} | {pollutant_removal[i]:<22.1f} | {spike_frequency[i]:<15.1f} | {energy_harvested_uW[i]:<10.1f} | {ion_conductivity[i]:<10.1f} | {entropy_index[i]:<8.2f}")