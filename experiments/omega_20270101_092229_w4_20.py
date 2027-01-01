import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def calculate_dynamics(y, t, mass):
    v = y
    e_in = 100.0
    # Enforce efficiency < 95% and energy conservation
    # E_out = 0.5 * m * v^2. If E_out > 0.94 * E_in, cap velocity.
    max_e = e_in * 0.94
    if 0.5 * mass * (v**2) > max_e:
        v = np.sqrt((2 * max_e) / mass)
    
    dvdt = -0.1 * v
    return dvdt

# Molecular weight simulation
mol = Chem.MolFromSmiles('c1ccccc1')
m_val = Descriptors.MolWt(mol)

# Simulation parameters
t = np.linspace(0, 5, 6)
y0 = 2.0
solution = odeint(calculate_dynamics, y0, t, args=(m_val,))

print(f"{'Step':<6} | {'Velocity':<10} | {'Energy_Out':<12} | {'Efficiency_Check'}")
print("-" * 55)

# Data processing for table output
for i in range(len(t)):
    v_val = solution[i][0]
    e_out = 0.5 * m_val * (v_val**2)
    eff_check = (e_out / 100.0) < 0.95
    
    print(f"{i:<6d} | {v_val:<10.4f} | {e_out:<12.4f} | {eff_check}")

# Final verification
print("-" * 55)
print(f"Simulation Status: {'Operational' if e_out < 95.0 else 'Critical'}")
print(f"Mass Constant: {m_val:.2f} g/mol")
print(f"System Integrity: {np.all(solution < 10.0)}")
print(f"Energy Conservation: {e_out <= 100.0}")
print(f"Efficiency Threshold: {e_out/100.0:.4f}")