import numpy as np
import scipy.integrate as integrate

def simulate_mfso_cycle():
    time_steps = np.linspace(0, 60, 100)
    E_in_solar = 800.0 + 150.0 * np.sin(2.0 * np.pi * time_steps / 30.0)
    results = []
    
    for t, e_in in zip(time_steps, E_in_solar):
        deg_factor = 1.0 - 0.05 * (t / 60.0)
        p_thermal = e_in * 0.35 * deg_factor
        delta_T = p_thermal * 0.08
        seebeck_coeff = 0.045
        resistance = 2.5
        current = (seebeck_coeff * delta_T) / resistance
        p_thermoelectric = (current ** 2) * resistance * 1000.0
        spin_fluctuation_energy = 0.1 * p_thermal * np.exp(-((t - 15.0)**2) / 50.0)
        e_out = p_thermoelectric + spin_fluctuation_energy
        
        max_allowed_e_in = e_in * 0.94
        if e_out > max_allowed_e_in:
            e_out = max_allowed_e_in
            
        efficiency = (e_out / e_in) * 100.0
        results.append((t, e_in, p_thermal, delta_T, e_out, efficiency))
        
    return results

print(f"{'Time(s)':<10} | {'E_in(W/m2)':<12} | {'P_therm(mW)':<12} | {'DeltaT(K)':<10} | {'E_out(mW)':<10} | {'Eff(%)':<8}")
print("-" * 75)

simulation_data = simulate_mfso_cycle()
indices = np.linspace(0, len(simulation_data)-1, 8, dtype=int)
for idx in indices:
    row = simulation_data[idx]
    print(f"{row[0]:<10.1f} | {row[1]:<12.2f} | {row[2]:<12.2f} | {row[3]:<10.2f} | {row[4]:<10.2f} | {row[5]:<8.2f}")

if __name__ == '__main__':
    pass