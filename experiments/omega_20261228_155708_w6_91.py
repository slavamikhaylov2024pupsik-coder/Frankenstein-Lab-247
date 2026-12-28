import numpy as np
from scipy.constants import epsilon_0, mu_0, pi

def calculate_effective_aperture(depth, freq, epsilon_r, sigma):
    c = 3e8
    wavelength = c / freq
    omega = 2 * pi * freq
    alpha = omega * np.sqrt((mu_0 * epsilon_0 * epsilon_r) / 2 * (np.sqrt(1 + (sigma / (omega * epsilon_0 * epsilon_r))**2) - 1))
    gain_base = 1.64
    ae_vacuum = (gain_base * wavelength**2) / (4 * pi)
    return ae_vacuum * np.exp(-2 * alpha * depth)

def compute_hashin_shtrikman_bounds(v1, e1, e2):
    v2 = 1 - v1
    return e2 + (v1 / (1/(e1-e2) + (v2/(3*e2))))

depths = [0.001, 0.005, 0.010, 0.025, 0.050]
freq = 2.4e9
eps_r = 50.0
sigma = 1.0
e1, e2 = 10e9, 2e9

print(f"{'Depth (m)':<12} | {'Aperture (m^2)':<15} | {'HS Bound (Pa)':<15}")
print("-" * 48)

for d in depths:
    ae = calculate_effective_aperture(d, freq, eps_r, sigma)
    hs = compute_hashin_shtrikman_bounds(0.3, e1, e2)
    print(f"{d:<12.3f} | {ae:<15.6e} | {hs:<15.2e}")