import numpy as np
from scipy.optimize import minimize

def eyring_viscosity_model(stress, temp, eta_0=1e12, V_act=1e-29, k_B=1.38e-23):
    """
    Calculates non-linear Eyring viscosity for the oxide/dielectric layer under stress.
    """
    stress_arr = np.atleast_1d(stress)
    term = V_act * np.abs(stress_arr) / (2.0 * k_B * temp)
    # Prevent overflow in sinh for very large stress values
    term = np.clip(term, -700.0, 700.0)
    sinh_val = np.sinh(term)
    # Avoid division by zero
    sinh_val = np.where(sinh_val == 0.0, 1e-15, sinh_val)
    viscosity = eta_0 * (term / sinh_val)
    return viscosity

def objective_function(params, stress_data, temp_data, target_viscosity):
    eta_0, V_act = params
    k_B = 1.38e-23
    pred = eyring_viscosity_model(stress_data, temp_data, eta_0, V_act, k_B)
    return np.sum((pred - target_viscosity) ** 2)

# Generate synthetic experimental data for oxide layer relaxation
stresses = np.linspace(1e7, 5e8, 5)
temperatures = np.full(5, 1200.0)
true_eta0 = 1e12
true_vact = 1.2e-29
target_viscosities = eyring_viscosity_model(stresses, temperatures, true_eta0, true_vact)

# Optimize parameters
initial_guess = [1e11, 1.0e-29]
result = minimize(objective_function, initial_guess, args=(stresses, temperatures, target_viscosities), method='Nelder-Mead')

optimized_eta0, optimized_vact = result.x
final_viscosities = eyring_viscosity_model(stresses, temperatures, optimized_eta0, optimized_vact)

print("Stress (Pa) | Temp (K) | Target Eta (Pa*s) | Model Eta (Pa*s)")
print("-" * 65)
for s, t, tv, mv in zip(stresses, temperatures, target_viscosities, final_viscosities):
    print(f"{s:10.2e} | {t:8.1f} | {tv:17.2e} | {mv:16.2e}")