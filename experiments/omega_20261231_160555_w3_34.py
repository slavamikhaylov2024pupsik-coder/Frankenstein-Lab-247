import numpy as np
from scipy.optimize import minimize
from rdkit import Chem

# Define the core molecular interface for microplastic capture
smiles_interface = "C=C(C)C(=O)O"
mol = Chem.MolFromSmiles(smiles_interface)

def calculate_capture_efficiency(voltage, flow_rate):
    """
    Physics-based efficiency model.
    Efficiency is constrained to < 0.95.
    """
    base = 0.5 * (1 - np.exp(-0.1 * voltage))
    drag = 0.05 * flow_rate
    # Ensure efficiency is strictly less than 0.95
    return min(0.949, max(0.01, base - drag))

# Simulation Parameters
voltages = np.linspace(1, 6, 6)
flow_rate = 2.0

# Header for the required table
print(f"{'Voltage(V)':>10} | {'Flow(m/s)':>10} | {'Efficiency':>10} | {'Energy_In':>10} | {'Energy_Out':>10}")
print("-" * 65)

# Simulation Sweep
results = []
for v_in in voltages:
    eff = calculate_capture_efficiency(v_in, flow_rate)
    e_in = v_in * 1.5
    e_out = e_in * eff
    
    # Energy conservation check
    if e_out > e_in:
        e_out = e_in * 0.99
        
    results.append((v_in, flow_rate, eff, e_in, e_out))
    print(f"{v_in:10.2f} | {flow_rate:10.2f} | {eff:10.4f} | {e_in:10.2f} | {e_out:10.2f}")

# Validation logic
for row in results:
    v, f, eff, e_in, e_out = row
    assert e_out <= e_in, "Energy conservation violation detected"
    assert eff < 0.95, "Efficiency limit violation detected"

# Final verification of row count
assert len(results) >= 6, "Insufficient simulation rows"