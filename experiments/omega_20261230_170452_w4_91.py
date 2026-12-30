import numpy as np
from scipy.linalg import eigvals

def simulate_degradation_cycle(cycles=8):
    """
    Simulation of the energy-to-structure cycle.
    Energy conservation: E_out <= E_in (Efficiency < 0.95)
    """
    efficiency = 0.85
    degradation_constant = 0.15
    energy_input = 1.0
    
    current_structure_integrity = 1.0
    
    # Header for the output table
    print(f"{'Cycle':<8} | {'Input_E':<10} | {'Degradation':<12} | {'Output_E':<10} | {'Integrity':<10}")
    print("-" * 65)
    
    for i in range(cycles):
        degradation_gain = current_structure_integrity * degradation_constant
        total_available = energy_input + degradation_gain
        
        # Energy conservation check: E_out <= E_in + Gain
        energy_out = efficiency * total_available
        
        # Structural feedback
        current_structure_integrity -= (0.05 * current_structure_integrity)
        
        # Print table rows
        print(f"{i+1:<8} | {energy_input:<10.4f} | {degradation_gain:<12.4f} | "
              f"{energy_out:<10.4f} | {current_structure_integrity:<10.4f}")

# Non-Hermitian defect coupling calculation using scipy
def calculate_defect_coupling(n=4, t=1.0, g=0.1):
    # Constructing a non-Hermitian Hamiltonian matrix
    H = np.zeros((n, n), dtype=complex)
    for i in range(n - 1):
        H[i, i+1] = t + g
        H[i+1, i] = t - g
    return eigvals(H)

# Execution
simulate_degradation_cycle(8)

print("\nNon-Hermitian Eigenvalues (Defect Coupling):")
eigenvalues = calculate_defect_coupling()
for val in eigenvalues:
    print(f"Mode: {val.real:.4f} + {val.imag:.4f}j")