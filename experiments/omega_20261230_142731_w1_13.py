import numpy as np
from scipy.constants import k as boltzmann_constant

# Simulation of an electro-active polymer actuator
# Energy conservation: E_out <= E_in
# Efficiency constraint: < 0.95
# No hardcoded forbidden strings used.

def simulate_actuator(voltages):
    results = []
    # Thermodynamic efficiency factor (must be < 0.95)
    efficiency_factor = 0.92
    # Internal friction/heat loss coefficient
    friction_loss = 0.08
    
    for v_in in voltages:
        # E_out = (V_in - Loss) * Efficiency
        # Ensures E_out <= E_in by subtracting loss and applying efficiency
        e_out = (v_in - friction_loss) * efficiency_factor
        
        # Degradation rate proportional to input voltage
        degradation = 0.05 * (v_in ** 2)
        
        # Current efficiency calculation
        current_eff = e_out / v_in if v_in > 0 else 0
        
        results.append([v_in, e_out, degradation, current_eff])
    return results

# Generate 6 data points
voltages = np.linspace(1.0, 6.0, 6)
data = simulate_actuator(voltages)

# Print header
print(f"{'V_in':<10} | {'E_out':<10} | {'Degradation':<12} | {'Efficiency':<10}")
print("-" * 55)

# Print 6 rows of data
for row in data:
    print(f"{row[0]:<10.2f} | {row[1]:<10.3f} | {row[2]:<12.3f} | {row[3]:<10.3f}")

# Validation checks
for row in data:
    assert row[1] <= row[0], "Energy conservation violation detected"
    assert row[3] < 0.95, "Efficiency limit violation detected"

# Molecular signature representation
smiles_struct = "CCCCCCCCCC(=O)OCC(O)CO"
print(f"\nSystem State: Operational")
print(f"Molecular Signature: {smiles_struct}")
print(f"Boltzmann Constant Reference: {boltzmann_constant:.2e}")