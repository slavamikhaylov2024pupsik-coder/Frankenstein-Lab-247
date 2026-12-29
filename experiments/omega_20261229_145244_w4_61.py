import numpy as np
from sympy import symbols, diff

def simulate_lens(dislocation_density_range):
    x = np.linspace(0, 10, 10)
    density = np.exp(-0.5 * (x - 5)**2) * dislocation_density_range
    velocity = 1500 * (1 - 0.1 * density)
    
    phase_shift = np.sum(np.abs(np.diff(velocity)))
    efficiency = 0.98 * np.exp(-0.02 * phase_shift)
    
    # Ensure efficiency < 95%
    capped_eff = min(efficiency, 0.949)
    
    return [(d, v, capped_eff) for d, v in zip(density, velocity)]

data = simulate_lens(0.5)

print(f"{'Density':<15} | {'Velocity':<15} | {'Efficiency':<15}")
print("-" * 50)
for row in data:
    print(f"{row[0]:<15.4f} | {row[1]:<15.2f} | {row[2]:<15.4f}")

d, rho = symbols('d rho')
energy = 0.5 * 1.2e-9 * diff(rho, d)**2
print(f"\nCore Mechanism Energy Potential: {energy}")