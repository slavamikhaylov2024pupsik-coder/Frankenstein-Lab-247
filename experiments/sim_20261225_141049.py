import numpy as np
from scipy.integrate import solve_ivp
import sys

# Parameters for Kratom extraction release from hydrogel
# Higuchi model constants for porous matrix
D_eff = 2.5e-11  # Effective diffusion coefficient (m^2/s)
C_sat = 15.0     # Saturation concentration in hydrogel (mg/mL)
H = 0.5          # Hydrogel thickness (mm)

# Magnetic control parameter (FePSe3 nanoparticle fraction)
phi_mag = 0.005  # Volume fraction of magnetic nanoparticles
B_amp = 0.3      # Magnetic field amplitude (T)
f_mag = 1.0      # Frequency (Hz)

# Time setup
t_span = (0, 7200)  # 2 hours in seconds
t_eval = np.linspace(*t_span, 300)

# Release rate modification due to magnetic field (Arrhenius-like)
# Field enhances diffusion coefficient by factor (1 + alpha*B^2)
alpha = 0.15  # Empirical coupling constant
D_mag = D_eff * (1 + alpha * B_amp**2 * phi_mag)

# Higuchi release equation: Q(t) = A * sqrt(D * C_sat * t)
# For a 1D slab of area A=1cm^2
def release_kinetics(t, D, C_sat, H):
    """Returns cumulative released amount Q(t) in mg"""
    # Higuchi model for slab geometry
    Q = 2 * C_sat * np.sqrt(D * t / np.pi) * (1 - (D * t / (6 * H**2)))
    # Clip negative values from approximation
    Q = np.maximum(Q, 0)
    return Q

# Simulate with magnetic field enhancement
Q_no_mag = release_kinetics(t_eval, D_eff, C_sat, H*1e-3)
Q_mag = release_kinetics(t_eval, D_mag, C_sat, H*1e-3)

# Calculate metrics
total_release_no_mag = Q_no_mag[-1]
total_release_mag = Q_mag[-1]
release_rate_ratio = total_release_mag / total_release_no_mag

# Find time to reach therapeutic threshold (assume 5mg target)
threshold = 5.0
t_5mg_no_mag = t_eval[np.where(Q_no_mag >= threshold)[0][0]]
t_5mg_mag = t_eval[np.where(Q_mag >= threshold)[0][0]]

print(f"=== Kratom Hydrogel Release Simulation ===")
print(f"Hydrogel thickness: {H} mm")
print(f"Magnetic field: {B_amp} T at {f_mag} Hz")
print(f"")
print(f"Cumulative release at 2h (no field): {total_release_no_mag:.2f} mg")
print(f"Cumulative release at 2h (with field): {total_release_mag:.2f} mg")
print(f"")
print(f"Release enhancement factor: {release_rate_ratio:.2f}x")
print(f"")
print(f"Time to reach 5mg therapeutic threshold:")
print(f"  - Without magnetic control: {t_5mg_no_mag/60:.1f} minutes")
print(f"  - With magnetic control: {t_5mg_mag/60:.1f} minutes")
print(f"")
print(f"Magnetic modulation efficiency: {(1 - t_5mg_mag/t_5mg_no_mag)*100:.1f}% faster threshold achievement")