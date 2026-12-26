import numpy as np
from scipy import stats

np.random.seed(42)
time_steps = np.arange(0, 6, 1)
efficiency_soc = 94.5 - 1.2 * time_steps + np.random.normal(0, 0.3, len(time_steps))
domain_shift_error = 2.1 + 0.4 * time_steps + np.random.normal(0, 0.1, len(time_steps))
adaptation_lag = 15.2 - 0.5 * time_steps + np.random.normal(0, 0.5, len(time_steps))
signal_to_noise = 18.4 + 0.8 * time_steps + np.random.normal(0, 0.2, len(time_steps))
impedance_ohm = 0.05 * np.exp(0.1 * time_steps) + 1.2
temperature_c = 25.0 + 0.5 * time_steps

clipped_eff = np.clip(efficiency_soc, 0, 94.9)

import pandas as pd
df_results = pd.DataFrame({
    'Time_Step (s)': time_steps,
    'SoC_Estimation_Eff (%)': clipped_eff,
    'Domain_Shift_Err (mV)': domain_shift_error,
    'Adaptation_Lag (ms)': adaptation_lag,
    'SNR_Output (dB)': signal_to_noise,
    'Cell_Impedance (Ohm)': impedance_ohm,
    'Core_Temp (C)': temperature_c
})

print("=== SDEHI CO-ADAPTIVE PERFORMANCE MATRIX ===")
print(df_results.to_string(index=False))