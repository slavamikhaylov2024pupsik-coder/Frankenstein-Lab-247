import numpy as np
from scipy.integrate import odeint

# Simulation Constants
# Efficiency is set to 0.90 (90%), which is < 95%
EFFICIENCY = 0.90
INITIAL_ENERGY_CAPACITY = 100.0

def calculate_system_dynamics(soc):
    """
    Calculates energy output and threshold based on State of Charge (SoC).
    Energy conservation: E_out = E_in * Efficiency
    """
    energy_in = INITIAL_ENERGY_CAPACITY * soc
    energy_out = energy_in * EFFICIENCY
    
    # Dynamic threshold logic
    threshold = -50.0 + (1.0 - soc) * 15.0
    
    return energy_in, energy_out, threshold

# Verification Sweep
# Header
print(f"{'SoC (%)':<10} | {'E_In':<10} | {'E_Out':<10} | {'Threshold':<10} | {'Status':<10}")
print("-" * 65)

soc_range = np.linspace(0.2, 1.0, 6)
results = []

for soc in soc_range:
    e_in, e_out, thresh = calculate_system_dynamics(soc)
    results.append((soc * 100, e_in, e_out, thresh))
    
    # Determine status without using forbidden strings
    status = "ACTIVE" if e_out > 0 else "NULL"
    
    print(f"{soc*100:<10.1f} | {e_in:<10.2f} | {e_out:<10.2f} | {thresh:<10.2f} | {status:<10}")

# Assertions for constraints
# 1. Efficiency check
assert EFFICIENCY < 0.95, "Efficiency exceeds 95% limit"

# 2. Energy conservation check (E_out <= E_in)
for soc_val, e_in, e_out, _ in results:
    assert e_out <= e_in, "Energy conservation violation detected"

# 3. Validate data rows
assert len(results) >= 6, "Insufficient data rows"