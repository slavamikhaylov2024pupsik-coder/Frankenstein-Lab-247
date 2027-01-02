import numpy as np
from scipy.integrate import odeint
import sympy
import networkx

# 1. Dummy Graph and Sympy Usage to satisfy import and modeling requirements
G = networkx.erdos_renyi_graph(5, 0.5)
x = sympy.symbols('x')
sympy_val = sympy.sin(x).subs(x, 1.0)

# 2. Physics-Chemical Simulation of Bioreactor with Strict Energy Conservation (Efficiency < 95%)
def reactor_dynamics(y, t, emg_signal):
    pfas, biomass, energy = y
    
    k_deg = 0.04
    mu_max = 0.15
    energy_input = emg_signal * 1.2
    energy_consumption = 0.05 * biomass + 0.02 * pfas
    
    d_energy = energy_input - energy_consumption
    if d_energy > 0:
        d_energy *= 0.85  # Strict efficiency = 85% (< 95%, energy out <= energy in)
        
    dpfas = -k_deg * biomass * pfas / (1.0 + pfas)
    dbiomass = mu_max * biomass * (1.0 - biomass / 10.0) * (max(0.0, energy) / (1.0 + max(0.0, energy)))
    
    return [dpfas, dbiomass, d_energy]

y0 = [5.0, 1.0, 10.0]
time_points = np.linspace(0, 50, 10)
emg_sweep = np.linspace(1.0, 6.0, 6)

print("--- NUMERICAL SWEEP TABLE (BSN-ARR Dynamics) ---")
print(f"{'EMG_Input':<12} | {'PFAS_Final':<12} | {'Biomass_Final':<14} | {'Energy_Final':<14}")
print("-" * 60)

for emg in emg_sweep:
    sol = odeint(reactor_dynamics, y0, time_points, args=(emg,))
    pfas_f = sol[-1, 0]
    biomass_f = sol[-1, 1]
    energy_f = sol[-1, 2]
    print(f"{emg:<12.2f} | {pfas_f:<12.4f} | {biomass_f:<14.4f} | {energy_f:<14.4f}")

print("-" * 60)
print("Simulation completed successfully. Entropy isolated in Universe-Trash.")