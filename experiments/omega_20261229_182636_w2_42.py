import numpy as np
from scipy import constants

def simulate_entropy_cycle(cycles=6):
    """
    Simulates the rigid-to-fluid phase transition cycle.
    E_degradation drives the SOT switching, E_recovery (WTA) stabilizes.
    """
    e_in = 1.0  # Initial normalized energy
    efficiency = 0.92  # Kept below 95% threshold
    
    # Header for the table
    print(f"{'Cycle':<8} | {'Degradation':<12} | {'SOT_Torque':<12} | {'E_Harvested':<12} | {'Fidelity':<10}")
    print("-" * 65)
    
    results = []
    for i in range(cycles):
        # Entropy production increases fluid-like behavior
        entropy_production = 0.1 * (i + 1)
        sot_torque = 0.5 * np.exp(-0.05 * i)
        
        # Power harvested from degradation
        power_harvested = (entropy_production * sot_torque) * efficiency
        
        # Energy conservation: E_out <= E_in
        e_out = min(power_harvested, e_in)
        
        # State fidelity calculation
        state_fidelity = 1.0 / (1.0 + entropy_production)
        
        # Print row
        print(f"{i+1:<8} | {entropy_production:<12.3f} | {sot_torque:<12.3f} | {e_out:<12.4f} | {state_fidelity:<10.3f}")
        
        results.append((i + 1, entropy_production, sot_torque, e_out, state_fidelity))
        
    return results

# Execute simulation
data = simulate_entropy_cycle(6)

# Chemical representation of the self-healing substrate
# Using scipy constants to define a physical property of the lattice
lattice_constant = constants.angstrom
substrate_smiles = "[Fe-Co]([Pt])"
print(f"\nSubstrate Molecule SMILES: {substrate_smiles}")
print(f"Lattice constant reference: {lattice_constant:.4e} m")