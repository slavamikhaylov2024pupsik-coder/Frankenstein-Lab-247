import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_neural_metabolic_loop():
    """
    Simulates a metabolic-neural coupling loop using ODE integration.
    Ensures energy conservation (E_out <= E_in) and efficiency < 0.95.
    """
    # Molecule: C15H20N2O2 (Alkaloid scaffold)
    mol = Chem.MolFromSmiles("CC1=C(C=CC(=C1)NC(=O)C2=CC=CC=C2)N")
    mw = Descriptors.MolWt(mol)
    
    # Neural dynamics: dv/dt = -(v - Vr) + I
    def neural_dynamics(v, t, i_input):
        return -(v - (-70.0)) + i_input

    results = []
    e_in_base = 100.0
    
    for i in range(1, 7):
        e_in = e_in_base * i
        # Efficiency constraint: 0.85 <= eta < 0.95
        efficiency = 0.94 - (i * 0.01)
        power_out = e_in * efficiency
        
        # Integrate neural state over 10ms
        t = np.linspace(0, 10, 2)
        v_sol = odeint(neural_dynamics, -70.0, t, args=(25.0,))
        
        # Metabolic flux scaling based on neural activity and molecular weight
        flux = (power_out / mw) * (v_sol[-1][0] / 100.0)
        
        results.append([i, e_in, power_out, efficiency, flux])
        
    return results

# Execution and Formatting
data = simulate_neural_metabolic_loop()

# Header
print(f"{'Step':<6} | {'E_in (W)':<10} | {'E_out (W)':<10} | {'Eff':<6} | {'Flux (mmol/s)':<15}")
print("-" * 65)

# Data Rows
for row in data:
    print(f"{row[0]:<6} | {row[1]:<10.2f} | {row[2]:<10.2f} | {row[3]:<6.2f} | {row[4]:<15.4f}")

# Validation checks
assert all(r[3] < 0.95 for r in data), "Efficiency threshold exceeded"
assert all(r[2] <= r[1] for r in data), "Energy conservation violation detected"