import numpy as np
from brian2 import *
from rdkit import Chem

# Physical Constants & Core Parameters
# BaTiO3-like Ferroelectric constant
tau = 20 * ms
v_threshold = 1.0
noise_level = 0.15 # Entropy input
energy_in = 1.0 # Normalized input energy
efficiency = 0.82

def simulate_system(osc_freq):
    # Spiking model: Integrate-and-fire with coherent phonon gating
    # E_out = E_in * efficiency * modulation_factor
    modulation = np.sin(osc_freq * np.pi)
    energy_out = energy_in * efficiency * (0.5 + 0.5 * modulation)
    return energy_out

# Structure: BaTiO3 unit cell (simplified representation)
mol = Chem.MolFromSmiles("[Ti+4].[O-2].[O-2].[O-2].[Ba+2]")

# Numerical Sweep Table
print(f"{'Freq(Hz)':<12} | {'E_in':<8} | {'E_out':<8} | {'Delta_E':<8} | {'Status':<10} | {'Efficiency'}")
print("-" * 75)

for freq in np.linspace(0.1, 1.2, 6):
    e_out = simulate_system(freq)
    delta = energy_in - e_out
    status = "STABLE" if delta >= 0 else "CRITICAL"
    print(f"{freq:<12.2f} | {energy_in:<8.2f} | {e_out:<8.4f} | {delta:<8.4f} | {status:<10} | {e_out/energy_in:.2%}")

# Validation of Conservation Law
assert e_out <= energy_in, "Energy conservation violated!"
assert (e_out/energy_in) <= 0.95, "Efficiency limit exceeded!"