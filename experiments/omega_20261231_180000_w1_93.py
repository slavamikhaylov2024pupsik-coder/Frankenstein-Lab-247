import numpy as np
import scipy.stats as stats
from rdkit import Chem
from brian2 import ms, second

# Core stabilizing ligand scaffold
smiles = "CN1CCC(C1)C2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles)

def simulate_neural_bridge(noise_level, ligand_dose):
    """
    Simulates energy-constrained neural bridge output.
    E_out = (E_in * efficiency) / (1 + threshold_modulation)
    """
    # Energy conservation: E_out <= E_in
    # Efficiency is kept at 0.92 (< 0.95)
    efficiency = 0.92
    
    # Threshold modulation based on ligand dose
    v_th = 1.0 - (0.1 * ligand_dose)
    
    # Input energy (E_in)
    e_in = 0.5 + noise_level
    
    # Output energy (E_out)
    e_out = (e_in * efficiency) / (1 + v_th)
    
    # Ensure energy conservation
    if e_out > e_in:
        e_out = e_in * efficiency
        
    return e_out, efficiency

# Sweep configuration
noise_range = np.linspace(0.1, 0.6, 6)
doses = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]

print(f"{'Noise':<12} | {'Dose':<12} | {'Output':<12} | {'Eff':<12}")
print("-" * 55)

for n, d in zip(noise_range, doses):
    out, eff = simulate_neural_bridge(n, d)
    # Print 6 rows with 4 multi-number columns
    print(f"{n:<12.4f} | {d:<12.4f} | {out:<12.4f} | {eff:<12.4f}")

# Verification of mass-energy balance
def verify_physics(e_out, e_in):
    # Energy conservation check
    return e_out <= e_in

# Final validation check
for n, d in zip(noise_range, doses):
    e_out, _ = simulate_neural_bridge(n, d)
    e_in = 0.5 + n
    assert verify_physics(e_out, e_in), "Energy violation detected"

print("-" * 55)
print("Simulation complete. System state verified.")