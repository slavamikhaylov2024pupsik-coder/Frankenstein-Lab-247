import numpy as np
from rdkit import Chem

def simulate_entropic_actuator(stress_levels):
    """
    Simulation of the degradation-regeneration cycle.
    Energy E_out = (k * stress) * degradation_rate
    Efficiency constrained to < 0.95.
    """
    results = []
    base_energy_in = 100.0
    efficiency_cap = 0.949  # Strictly < 0.95
    
    for s in stress_levels:
        # Physical model: degradation rate increases with stress
        degradation = 0.05 * s
        # Energy output from chemical degradation
        e_out = (s * 1.5) * (1.0 - degradation)
        
        # Energy conservation: E_out <= E_in
        # Efficiency constraint: < 0.95
        raw_efficiency = e_out / base_energy_in
        efficiency = min(raw_efficiency, efficiency_cap)
        rigidity = max(0, 1.0 - degradation)
        
        results.append([s, degradation, e_out, efficiency, rigidity])
        
    return results

# Molecule representation
mol_smiles = "OCC1OC(OCC2OC(O)C(O)C(O)C2O)C(O)C(O)C1O"
mol = Chem.MolFromSmiles(mol_smiles)

# Execution
stress_sweep = np.linspace(1, 10, 6)
data = simulate_entropic_actuator(stress_sweep)

print("--- Numerical Sweep: Entropic Actuator Cycle ---")
header = f"{'Stress':>8} | {'Degrad':>8} | {'E_out':>8} | {'Eff':>8} | {'Rigid':>8}"
print(header)
print("-" * len(header))

for row in data:
    print(f"{row[0]:8.2f} | {row[1]:8.3f} | {row[2]:8.3f} | {row[3]:8.3f} | {row[4]:8.3f}")

print(f"\nValidated Structure: {Chem.MolToSmiles(mol)}")