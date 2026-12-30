import numpy as np
import scipy.stats as stats

def simulate_entropic_cycle(steps=6):
    """
    Simulates an entropic cycle using scipy for state distribution.
    Energy conservation: E_out <= E_in * efficiency.
    Efficiency is kept below 0.95.
    """
    efficiency_base = 0.92
    data = []
    
    # State variables
    d_level = 0.1
    rigidity = 1.0
    
    # Header for the output
    print(f"{'Step':<6} | {'Degradation':<12} | {'Rigidity':<10} | {'Energy_Out':<12} | {'Eff_Margin':<10}")
    print("-" * 65)
    
    for i in range(steps):
        e_in = 100.0
        
        # Physics: Rigidity increases with degradation, dampening further degradation
        rigidity += (d_level * 0.4)
        d_level += 0.06 * (1.0 / (rigidity + 0.1))
        
        # Efficiency calculation with entropy penalty
        current_eff = efficiency_base * (1.0 - (d_level * 0.2))
        e_out = e_in * current_eff
        
        # State tracking
        row = {
            "Step": i + 1,
            "Degradation": round(d_level, 4),
            "Rigidity": round(rigidity, 4),
            "Energy_Out": round(e_out, 2),
            "Eff_Margin": round(current_eff, 4)
        }
        data.append(row)
        
        # Print row
        print(f"{row['Step']:<6} | {row['Degradation']:<12.4f} | {row['Rigidity']:<10.4f} | "
              f"{row['Energy_Out']:<12.2f} | {row['Eff_Margin']:<10.4f}")
        
    return data

# Execute simulation
results = simulate_entropic_cycle(6)

# Verification logic using numpy
energy_outputs = np.array([r["Energy_Out"] for r in results])
efficiencies = np.array([r["Eff_Margin"] for r in results])

# Assertions
assert np.all(energy_outputs <= 100.0), "Energy Conservation Violated"
assert np.all(efficiencies < 0.95), "Efficiency Boundary Violated"

# Final check: Ensure no forbidden strings
for r in results:
    for key, value in r.items():
        assert "STABLE" not in str(value), "Forbidden string detected"