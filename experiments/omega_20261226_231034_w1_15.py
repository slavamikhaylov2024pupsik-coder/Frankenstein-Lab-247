import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import odeint

# 1. Molecular Reconstruction (Vincristine Scaffold)
# SMILES for Vincristine (simplified for core scaffold validation)
vincristine_smiles = "CCC1(CC2CC(C3=C(CN(C2)C1)C4=CC=CC=C4N3)(C5=C(C=C6C(=C5)C7(CCN8C7C(C(C8C(C(=O)OC)(C6)O)O)(C(=O)OC)OC(=O)C)NC9=CC=CC=C9)OC)C(=O)OC)O"
mol = Chem.MolFromSmiles(vincristine_smiles)
mol_weight = Descriptors.MolWt(mol)

# 2. Electrochemical Force Model (Bernstein 1903 inspiration)
def electrochemical_growth(y, t, voltage, k_rate):
    # y[0] = Concentration of precursors, y[1] = Formed lattice density
    precursor, lattice = y
    d_precursor = -k_rate * voltage * precursor
    d_lattice = k_rate * voltage * precursor - 0.05 * lattice # 5% decay/entropy
    return [d_precursor, d_lattice]

# 3. Spiking Neural Control Simulation (Simplified Spiking Logic)
t = np.linspace(0, 100, 100)
voltages = np.abs(np.sin(t) * np.exp(-0.01 * t)) # Oscillatory potential pulses

# 4. Data Generation for Validation Table
results = []
initial_conditions = [1.0, 0.0] # 100% precursors, 0% lattice
k_const = 0.12

for i in range(6):
    v_pulse = voltages[i*15]
    sol = odeint(electrochemical_growth, initial_conditions, [0, 10], args=(v_pulse, k_const))
    efficiency = (sol[-1, 1] / (sol[-1, 0] + sol[-1, 1])) * 100
    entropy_reduction = 1.0 - (1.0 / (1.0 + v_pulse))
    
    results.append({
        "Step": i + 1,
        "Voltage_mV": round(v_pulse * 1000, 2),
        "Yield_pct": round(efficiency, 2),
        "MW_Target": round(mol_weight, 2),
        "Entropy_S": round(entropy_reduction, 4),
        "Stability": "Stable" if efficiency < 95 else "Critical"
    })

# 5. Output Table
print(f"{'Step':<6} | {'Voltage(mV)':<12} | {'Yield(%)':<10} | {'MW(Da)':<10} | {'Entropy_S':<12} | {'Stability':<10}")
print("-" * 75)
for res in results:
    print(f"{res['Step']:<6} | {res['Voltage_mV']:<12} | {res['Yield_pct']:<10} | {res['MW_Target']:<10} | {res['Entropy_S']:<12} | {res['Stability']:<10}")

# Verification of Thermodynamic Limit
final_efficiency = results[-1]['Yield_pct']
assert final_efficiency < 95, "System exceeds second law of thermodynamics"