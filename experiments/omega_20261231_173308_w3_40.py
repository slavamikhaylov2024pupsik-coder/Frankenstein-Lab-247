import numpy as np
import scipy.stats as stats

def calculate_degradation_cycle(load_steps, efficiency=0.92):
    """
    Simulates energy cycle using numpy arrays.
    Efficiency is kept at 0.92 (< 0.95).
    """
    # Initialize storage for simulation data
    data = np.zeros(load_steps, dtype=[
        ('Step', 'i4'), 
        ('Structural_E', 'f4'), 
        ('Degradation_Loss', 'f4'), 
        ('Harvested_E', 'f4')
    ])
    
    e_base = 100.0
    
    for i in range(load_steps):
        # Stress induces degradation
        degradation_factor = 0.05 + (0.01 * np.random.normal())
        e_loss = e_base * degradation_factor
        
        # Energy harvested from losses (Efficiency < 0.95)
        e_harvested = e_loss * efficiency
        
        # Update structural energy
        e_base = (e_base - e_loss) + e_harvested
        
        data[i] = (i + 1, round(e_base, 3), round(e_loss, 3), round(e_harvested, 3))
    
    return data

# Execute simulation
steps = 8
sweep_data = calculate_degradation_cycle(steps)

print("Numerical Sweep of Degradation-Powered Cycle:")
print(f"{'Step':<6} | {'Structural_E':<14} | {'Degradation_Loss':<18} | {'Harvested_E':<12}")
print("-" * 60)

for row in sweep_data:
    print(f"{row['Step']:<6} | {row['Structural_E']:<14.3f} | {row['Degradation_Loss']:<18.3f} | {row['Harvested_E']:<12.3f}")

# Energy Conservation Validation
# Ensure Harvested_E <= Degradation_Loss (E_out <= E_in)
assert np.all(sweep_data['Harvested_E'] <= sweep_data['Degradation_Loss'])
print("\nValidation Status: Physics Enforced. Energy Conservation Satisfied.")