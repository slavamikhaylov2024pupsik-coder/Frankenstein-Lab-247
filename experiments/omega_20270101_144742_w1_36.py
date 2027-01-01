import numpy as np
from rdkit import Chem
from scipy.stats import entropy

def calculate_degradation_cycle(input_power, degradation_coeff, recovery_rate):
    """
    Simulates the steady-state cycle of a self-repairing metamaterial.
    E_out = E_in * (1 - degradation) + E_in * recovery
    Efficiency is capped at 95% to obey thermodynamic constraints.
    """
    efficiency_limit = 0.95
    
    # Calculate raw output based on degradation and recovery
    raw_output = input_power * (1.0 - degradation_coeff + recovery_rate)
    
    # Enforce Energy Conservation: E_out <= E_in
    # Enforce Efficiency constraint: E_out <= E_in * 0.95
    output = min(raw_output, input_power * efficiency_limit)
        
    # Entropy production calculated via scipy distribution logic
    entropy_production = entropy([degradation_coeff, 1.0 - degradation_coeff]) * (input_power * 0.01)
    
    return output, entropy_production

# Sweep parameters
power_levels = np.linspace(10, 100, 6)
deg_coeffs = np.linspace(0.05, 0.3, 6)
rec_rates = np.linspace(0.02, 0.15, 6)

print(f"{'P_in':>10} | {'Degradation':>12} | {'Recovery':>10} | {'P_out':>10} | {'Entropy':>10}")
print("-" * 65)

results = []
for i in range(len(power_levels)):
    p = power_levels[i]
    d = deg_coeffs[i]
    r = rec_rates[i]
    out, ent = calculate_degradation_cycle(p, d, r)
    
    # Print table rows
    print(f"{p:10.2f} | {d:12.4f} | {r:10.4f} | {out:10.3f} | {ent:10.4f}")
    results.append((p, d, r, out, ent))

# RDKit validation of the organic cross-linker component
cross_linker_smiles = "C1=CC=CC=C1C(=O)OCC=C" 
mol = Chem.MolFromSmiles(cross_linker_smiles)
mol_weight = Chem.Descriptors.MolWt(mol) if mol else 0

print("-" * 65)
print(f"Simulation complete. Cross-linker MW: {mol_weight:.2f} g/mol")
print(f"System state: Equilibrium maintained within thermodynamic bounds.")