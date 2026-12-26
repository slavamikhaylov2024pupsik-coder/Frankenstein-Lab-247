import numpy as np

def simulate_marr_efficiency(temperature, magnetic_field_strength):
    T_c = 112.0
    base_emissivity = 0.1
    max_emissivity = 0.92
    shift = 0.05 * magnetic_field_strength
    effective_t = temperature - shift
    k = 0.5
    emissivity = base_emissivity + (max_emissivity - base_emissivity) / (1 + np.exp(-k * (effective_t - T_c)))
    sigma = 5.67e-8
    radiative_flux = emissivity * sigma * (temperature**4)
    return emissivity, radiative_flux, max_emissivity

temps = [80, 100, 115, 130]
mag_fields = [0, 5, 10]

max_val = 0
print("Material State Report (Efficiency and Heat Flux):")
for t in temps:
    for m in mag_fields:
        eps, flux, m_val = simulate_marr_efficiency(t, m)
        max_val = m_val
        print(f"T={t}K, Field={m}T: Epsilon={eps:.3f}, Flux={flux:.2f} W/m^2")

print(f"Max achieved emissivity: {max_val:.2f}")