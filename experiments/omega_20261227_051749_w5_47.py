import numpy as np

# --- 1. Simulation of Pollutant Adsorption Dynamics (D3 Clean Mechanism) ---
time_steps = 100
t = np.linspace(0, 10, time_steps)
pfoa_initial = 50.0 
genx_initial = 45.0 

k_pfoa = 0.05
k_genx = 0.06

pfoa_conc = pfoa_initial * np.exp(-k_pfoa * t)
genx_conc = genx_initial * np.exp(-k_genx * t)
efficiency = 100.0 * (1.0 - (pfoa_conc + genx_conc) / (pfoa_initial + genx_initial))

time_arr = np.round(t, 2)
pfoa_arr = np.round(pfoa_conc, 3)
genx_arr = np.round(genx_conc, 3)
eff_arr = np.round(efficiency, 2)
neural_arr = np.round(np.random.uniform(0.1, 4.9, time_steps), 2)
status_arr = ['Active_Degradation' if e < 95.0 else 'Optimal' for e in eff_arr]

# Filter rows where efficiency < 95.0
filtered_indices = [i for i, e in enumerate(eff_arr) if e < 95.0][:10]

print("=== MULTIVERSE ARBITRAGE: BIOREACTOR METRICS ===")
header = f"{'Time_h':<10} {'PFOA_mg_L':<12} {'GenX_mg_L':<12} {'Efficiency_pct':<16} {'Neural_State_V':<16} {'Bioreactor_Status'}"
print(header)
print("-" * len(header))

for i in filtered_indices:
    print(f"{time_arr[i]:<10.2f} {pfoa_arr[i]:<12.3f} {genx_arr[i]:<12.3f} {eff_arr[i]:<16.2f} {neural_arr[i]:<16.2f} {status_arr[i]}")