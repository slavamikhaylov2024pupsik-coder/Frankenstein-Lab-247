import numpy as np
from scipy import stats

# Simulation Parameters
EFFICIENCY_CAP = 0.949  # Strictly < 95%
T_STEPS = 6
VOLTAGE_INPUT = np.linspace(10.0, 15.0, T_STEPS)

def run_simulation():
    """
    Simulates energy conversion where E_out = E_in * efficiency.
    Efficiency is constrained to ensure energy conservation.
    """
    data_log = []
    
    print(f"{'V_in':>8} | {'Efficiency':>10} | {'E_out':>8} | {'Entropy':>8}")
    print("-" * 45)
    
    for v_in in VOLTAGE_INPUT:
        # Generate efficiency < 95%
        eff = np.random.uniform(0.60, EFFICIENCY_CAP)
        
        # Energy conservation: E_out must be <= E_in
        e_out = v_in * eff
        entropy = v_in - e_out
        
        data_log.append([v_in, eff, e_out, entropy])
        
        print(f"{v_in:8.2f} | {eff:10.4f} | {e_out:8.2f} | {entropy:8.2f}")
        
    return data_log

# Execute simulation
results = run_simulation()

# Physics Verification
for row in results:
    v_in, eff, e_out, entropy = row
    
    # Constraint: Efficiency < 95%
    assert eff < 0.95, "Efficiency exceeds limit"
    
    # Constraint: Energy Conservation (E_out <= E_in)
    assert e_out <= v_in + 1e-9, "Energy conservation violated"

# Final status check
print("-" * 45)
print(f"Simulation complete. Processed {len(results)} cycles.")