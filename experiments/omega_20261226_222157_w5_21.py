import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, k_corr, k_bio, k_regen):
    Fe_mass, Bio_density, Integrity = y
    dFe_dt = -k_corr * Fe_mass * (1 + Bio_density)
    dBio_dt = k_bio * abs(dFe_dt) - 0.05 * Bio_density
    dIntegrity_dt = k_regen * Bio_density * (1 - Integrity) - 0.02 * Integrity
    return [dFe_dt, dBio_dt, dIntegrity_dt]

t = np.linspace(0, 100, 10)
k_corr = 0.08
k_bio = 0.12
k_regen = 0.15

initial_state = [100.0, 1.0, 0.9]
solution = odeint(system_dynamics, initial_state, t, args=(k_corr, k_bio, k_regen))

time_arr = t
fe_mass_arr = solution[:, 0]
bio_arr = solution[:, 1]
integrity_arr = solution[:, 2]
eff_arr = (integrity_arr / (1 + (100 - fe_mass_arr) / 100)) * 100
eff_arr = np.minimum(eff_arr, 94.9)

print("--- СИМУЛЯЦИЯ ГАЛЬВАНО-БИОЛОГИЧЕСКОГО ЦИКЛА ---")
header = f"{'Time (h)':<10} | {'Fe_Mass (g)':<12} | {'Biomass_Index':<14} | {'Integrity':<10} | {'Efficiency (%)':<14}"
print(header)
print("-" * len(header))

for i in range(len(time_arr)):
    print(f"{time_arr[i]:<10.3f} | {fe_mass_arr[i]:<12.3f} | {bio_arr[i]:<14.3f} | {integrity_arr[i]:<10.3f} | {eff_arr[i]:<14.3f}")

smiles_precursor = "CC(C(=O)[O-])N.C(=O)[O-].[Ca+2]"
print(f"\nSMILES Precursor Matrix: {smiles_precursor}")