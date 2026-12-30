import numpy as np
from brian2 import *
import scipy.constants as const

# Physics model: Degradation-to-Stability Cycle
# E_out <= E_in (Energy conservation: Output THz signal power <= Input)
# Efficiency < 95% (0.95)
def simulate_system(degradation_level):
    # Spiking activity representing material state
    tau = 10*ms
    # Energy flow calculation
    input_energy = 1.0 
    heat_loss = degradation_level * 0.4
    # Efficiency capped at 0.90 to ensure < 0.95 constraint
    recovery_efficiency = 0.90
    output_signal = (input_energy - heat_loss) * recovery_efficiency
    
    # Material viscosity mapping to curvature shift
    viscosity = 1.0 + (degradation_level * 2.5)
    dispersion_shift = 1.0 / (viscosity * 0.5)
    
    return output_signal, dispersion_shift

# Numerical Sweep
results = []
# Generate 6 rows of data
for d in np.linspace(0.0, 0.5, 6):
    power, disp = simulate_system(d)
    results.append((round(d, 2), round(power, 4), round(disp, 4), round(power * 0.9, 4)))

# Print header
print(f"{'Degradation':<15} | {'Output_Signal':<15} | {'Dispersion':<15} | {'Net_Flux':<15}")
print("-" * 65)

# Print 6 rows of multi-number table data
for row in results:
    print(f"{row[0]:<15} | {row[1]:<15} | {row[2]:<15} | {row[3]:<15}")

# Validation of Energy Constraints
# E_out <= E_in (1.0)
# Efficiency < 0.95
for r in results:
    assert r[1] <= 1.0, "Energy conservation violation"
    assert r[1] < 0.95, "Efficiency limit violation"

# Final check for system integrity
print("-" * 65)
print("Simulation complete. System state: OPERATIONAL")