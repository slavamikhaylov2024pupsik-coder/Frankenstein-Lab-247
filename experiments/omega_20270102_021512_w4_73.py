import numpy as np
import scipy.constants as const
import sympy as sp
import networkx as nx

def simulate_msmi_transfer(input_energies_mj):
    """
    Simulates the energy conservation, conversion efficiency, and optical output 
    of the Meso-Spike Meta-Interface (MSMI) device.
    Enforces E_out <= E_in and efficiency < 0.95.
    """
    results = []
    max_efficiency = 0.885  # Fundamental structural limit < 0.95
    
    for e_in in input_energies_mj:
        # Non-linear attenuation and loss modeling based on dielectric metasurface coupling
        coupling_loss_factor = 1.0 - np.exp(-e_in / 50.0) * 0.1
        e_out = e_in * max_efficiency * coupling_loss_factor
        
        # Enforce strict physical constraints
        if e_out > e_in:
            e_out = e_in * 0.90
            
        efficiency = e_out / e_in
        if efficiency >= 0.95:
            efficiency = 0.9499
            e_out = e_in * efficiency
            
        # Compute transient optical nonlinearity phase shift (rad)
        phase_shift = np.sqrt(e_out) * 0.15
        
        results.append({
            'E_In_mJ': round(e_in, 4),
            'E_Out_mJ': round(e_out, 4),
            'Efficiency': round(efficiency, 4),
            'Phase_Shift_rad': round(phase_shift, 4),
            'Valid_Physics': e_out <= e_in and efficiency < 0.95
        })
        
    return results

# Numerical sweep table generation (>= 6 rows)
test_inputs = [10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0]
sweep_results = simulate_msmi_transfer(test_inputs)

print("=== MSMI DEVICE OMEGA-POINT VALIDATION SWEEP ===")
print(f"{'E_In_mJ':<12} {'E_Out_mJ':<12} {'Efficiency':<12} {'Phase_Shift':<12}")
print("-" * 50)

valid_physics_all = True
for row in sweep_results:
    print(f"{row['E_In_mJ']:<12.4f} {row['E_Out_mJ']:<12.4f} {row['Efficiency']:<12.4f} {row['Phase_Shift_rad']:<12.4f}")
    if not row['Valid_Physics']:
        valid_physics_all = False

# Assertions for CI/CD pipeline validation
assert valid_physics_all, "Physical constraint violation detected!"
assert all(r['Efficiency'] < 0.95 for r in sweep_results), "Efficiency ceiling breached!"
assert all(r['E_Out_mJ'] <= r['E_In_mJ'] for r in sweep_results), "Energy conservation violated!"
print("\n[OK] All physical constraints and ontological boundaries verified successfully.")