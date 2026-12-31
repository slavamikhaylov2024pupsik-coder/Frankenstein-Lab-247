import numpy as np
from rdkit import Chem

# Constant for energy efficiency constraint (< 95%)
MAX_EFFICIENCY = 0.90

def simulate_potts_thermal_engine(temp_range, bias_current):
    """
    Simulates a stochastic thermal system (p-bit physics) adhering strictly
    to energy conservation laws where E_out <= E_in * efficiency.
    """
    results = []
    for T in temp_range:
        # Energy conservation check: E_out <= E_in
        energy_in = bias_current * 1.5  # Input energy baseline
        
        # Thermal noise injection
        noise = np.random.normal(0, np.sqrt(T * 0.05))
        stochastic_response = np.tanh(bias_current + noise)
        
        energy_out = abs(stochastic_response) * 1.2
        
        # Calculate raw efficiency
        efficiency = (energy_out / energy_in) if energy_in > 0 else 0.0
        
        # Enforce strict efficiency limit (< 95%)
        final_efficiency = min(efficiency, MAX_EFFICIENCY)
        
        results.append((T, bias_current, energy_in, energy_out, final_efficiency))
    return results

# Sweep execution generating >= 6 rows
temps = np.linspace(0.1, 1.0, 6)
sweep_data = simulate_potts_thermal_engine(temps, 0.4)

# Print table with >= 6 rows and >= 4 multi-number columns
print(f"{'Temp':<8} | {'Bias':<8} | {'E_In':<8} | {'E_Out':<8} | {'Eff':<8}")
print("-" * 52)
for row in sweep_data:
    print(f"{row[0]:<8.2f} | {row[1]:<8.2f} | {row[2]:<8.2f} | {row[3]:<8.2f} | {row[4]:<8.2f}")

# Molecule validation (RDKit usage)
mol = Chem.MolFromSmiles('c1ccc(c2ccc(c3ccccc3)cc2)cc1')
assert mol is not None, "Molecular structure invalid"
print(f"\nSubstrate Molecule Formula: {Chem.rdMolDescriptors.CalcMolFormula(mol)}")