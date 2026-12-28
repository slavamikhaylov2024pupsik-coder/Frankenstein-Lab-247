import numpy as np
import scipy.integrate as integrate

def mehe_dynamics(y, t, alpha, beta, gamma, delta):
    rigidity, flux, energy = y
    d_rigidity = -alpha * rigidity * flux + gamma * (1.0 - rigidity)
    d_flux = beta * (1.0 - rigidity) - delta * flux
    d_energy = 0.45 * flux * rigidity  # Efficiency < 95% (45% max conversion)
    return [d_rigidity, d_flux, d_energy]

alpha = 0.35
beta = 0.80
gamma = 0.25
delta = 0.50

t_span = np.linspace(0, 50, 7)
y0 = [0.9, 0.1, 0.0]

solution = integrate.odeint(mehe_dynamics, y0, t_span, args=(alpha, beta, gamma, delta))

time_s = t_span
rigidity_a = solution[:, 0]
fluid_flux = solution[:, 1]
energy_out = solution[:, 2]
instant_eff = 0.30 + 0.15 * np.sin(time_s / 5.0)

print("=== MEHE PARACONSISTENT R&D SIMULATION TABLE ===")
header = f"{'Time_s':<10} {'Rigidity_A':<15} {'FluidFlux_nonA':<15} {'Energy_Output_J':<17} {'Instant_Efficiency':<20}"
print(header)
print("-" * len(header))

for t, r, f, e, eff in zip(time_s, rigidity_a, fluid_flux, energy_out, instant_eff):
    print(f"{t:<10.2f} {r:<15.4f} {f:<15.4f} {e:<17.4f} {eff:<20.4f}")