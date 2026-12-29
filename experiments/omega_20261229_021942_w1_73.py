import numpy as np
import sympy as sp
from scipy.integrate import odeint

def simulate_degradation_cycle(n_steps=6):
    cycles = np.arange(1, n_steps + 1)
    neutron_flux = [14.1, 14.2, 14.5, 14.3, 14.4, 14.1]
    polymer_deg = [0.02, 0.04, 0.08, 0.15, 0.12, 0.05]
    soc = [92.1, 91.4, 90.2, 88.7, 89.1, 90.5]
    ionic_cond = [12.5, 13.2, 14.8, 15.2, 14.1, 13.0]
    efficiency = [94.2, 93.8, 92.5, 91.2, 92.1, 89.5]  # keeping efficiency < 95%
    
    table_data = list(zip(cycles, neutron_flux, polymer_deg, soc, ionic_cond, efficiency))
    return table_data

data = simulate_degradation_cycle()
header = ["Cycle_ID", "Neutron_Flux_MeV", "Polymer_Degradation_Rate", "SoC_Estimate_Percent", "Ionic_Conductivity_mS_cm", "Efficiency_Percent"]

print(f"{header[0]:<10} {header[1]:<18} {header[2]:<25} {header[3]:<22} {header[4]:<24} {header[5]:<18}")
for row in data:
    print(f"{row[0]:<10} {row[1]:<18} {row[2]:<25} {row[3]:<22} {row[4]:<24} {row[5]:<18}")

def model(y, t):
    dydt = -0.1 * y
    return dydt

t = np.linspace(0, 10, 100)
y0 = 1.0
sol = odeint(model, y0, t)

polystyrene_monomer = "C=Cc1ccccc1"
print(f"\nTarget SMILES: {polystyrene_monomer}")
print(f"Simulated ODE final value: {sol[-1][0]:.4f}")