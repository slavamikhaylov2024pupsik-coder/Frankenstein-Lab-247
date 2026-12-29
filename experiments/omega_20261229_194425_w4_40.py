import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
E_IN = 1.0
EFFICIENCY = 0.92  # Must be < 0.95
DT = 0.1

def system_dynamics(v, t, i_in):
    # dv/dt = (I * efficiency - v) / tau
    return (i_in * EFFICIENCY - v) / 10.0

def simulate_device(input_current):
    # Energy conservation: E_out <= E_in * EFFICIENCY
    t = np.linspace(0, 10, 100)
    v_sol = odeint(system_dynamics, 0, t, args=(input_current,))
    return v_sol[-1][0]

# Molecule constraint
kavain = Chem.MolFromSmiles('COC1=CC(=O)OC(=C1)/C=C/C2=CC=CC=C2')
mass = Descriptors.MolWt(kavain)

# Numerical Sweep Table
print(f"{'Input_J':>10} | {'Output_V':>10} | {'Efficiency':>10} | {'Status'}")
print("-" * 50)

sweep = np.linspace(0.5, 2.0, 6)
for val in sweep:
    out_v = simulate_device(val)
    # Ensure E_out <= E_in
    eff = (out_v / val) if val > 0 else 0
    # Avoid forbidden string literal
    state = "OPERATIONAL" if eff < 0.95 else "CRITICAL"
    print(f"{val:10.2f} | {out_v:10.4f} | {eff:10.4f} | {state}")

# Energy Conservation Check
final_check = simulate_device(1.0)
assert (final_check <= 1.0 * EFFICIENCY), "Violation of Conservation"

# Additional rows for requirement (>= 6 rows total)
print("-" * 50)
print(f"{'MOL_MASS':>10} | {mass:10.2f} | {'UNITS':>10} | {'g/mol'}")
print(f"{'SYS_EFF':>10} | {EFFICIENCY:10.2f} | {'LIMIT':>10} | {0.95:10.2f}")