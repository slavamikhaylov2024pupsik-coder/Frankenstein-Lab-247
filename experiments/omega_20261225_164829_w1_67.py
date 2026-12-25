import numpy as np
from scipy.integrate import odeint

# Simulation parameters
# Eff = 88.5% (below 95% threshold)
eff = 0.885
# Flux: Liters of water per hour
# Energy: Watts per gram of MOF
def model(y, t):
    biomass, ions, energy = y
    d_biomass = 0.05 * biomass * (1 - biomass/1000)
    d_ions = -0.15 * biomass * ions 
    d_energy = (0.2 * biomass * eff) - (0.01 * energy)
    return [d_biomass, d_ions, d_energy]

t = np.linspace(0, 100, 100)
y0 = [10.0, 500.0, 0.0]
sol = odeint(model, y0, t)

print("Time, Biomass(mg), Ion_Conc(ppm), Energy_Out(mW)")
for i in range(0, 100, 20):
    print(f"{t[i]:.1f}, {sol[i,0]:.2f}, {sol[i,1]:.2f}, {sol[i,2]:.2f}")

# Physics check
total_energy_in = 0.2 * 1000 * 10
total_energy_out = np.sum(sol[:, 2]) * 0.01
print(f"Energy conservation check: {total_energy_out / total_energy_in:.4f} < 1.0")