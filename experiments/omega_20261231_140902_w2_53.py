import numpy as np
from scipy.integrate import odeint

# Constants for BHCS mechanism
K_B = 1.38e-23
T = 300
EFFICIENCY_LIMIT = 0.95

def hamiltonian_energy(potential, charge_density):
    # E = 0.5 * C * V^2
    return 0.5 * charge_density * (potential**2)

def degradation_rate(potential, spin_state):
    # Rate proportional to potential and antiferromagnetic coupling
    return (potential * spin_state) * 0.85

def simulate_system():
    potentials = np.linspace(0.1, 1.2, 7)
    spin_states = [0.1, 0.2, 0.4, 0.5, 0.6, 0.8, 0.9]
    
    # Header for the table
    print(f"{'Potential':<12} | {'Spin':<8} | {'Energy_In':<12} | {'Efficiency':<10}")
    print("-" * 50)
    
    for p, s in zip(potentials, spin_states):
        energy_in = hamiltonian_energy(p, 1.0)
        rate = degradation_rate(p, s)
        # Ensure energy conservation: E_out <= E_in
        energy_out = min(rate * 0.9, energy_in)
        
        # Enforce efficiency limit < 95%
        efficiency = min(energy_out / (energy_in + 1e-9), EFFICIENCY_LIMIT - 0.01)
        
        # Print row data
        print(f"{p:<12.2f} | {s:<8.2f} | {energy_in:<12.4f} | {efficiency:<10.3f}")

# Execute simulation
simulate_system()

# SMILES representation of the polymeric catalytic interface
catalytic_site = "C1=CC=C(C=C1)N2C3=CC=CC=C3[Fe-2]45(N2C6=CC=CC=C6C7=C4C=CC=N7)N8C9=CC=CC=C9C%10=C5C=CC=N%10C8=C%11C=CC=N%11"
print(f"\nSMILES_CORE: {catalytic_site}")