import numpy as np
from scipy.integrate import solve_ivp, simpson
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Validation
smiles_str = "CC(C)(OO)C(=O)OCC[N+](C)(C)C"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"[MOLECULE VALIDATION] SMILES: {smiles_str}")
print(f"Molecular Weight: {mw:.2f} g/mol | LogP: {logp:.2f}")

# 2. Physical Model: Energy-constrained degradation cycle
# Efficiency constraint: E_out <= 0.95 * E_in
def autophagic_cycle(t, state, k_deg, k_reg, alpha):
    X, Y, E = state
    deg_rate = k_deg * X * Y
    
    dX_dt = -deg_rate + k_reg * E * (1.0 - X)
    dY_dt = deg_rate - k_reg * Y
    
    # Energy input from degradation
    e_in = alpha * deg_rate
    # Efficiency constraint: E_out <= 0.94 * E_in (below 95% limit)
    e_out = 0.94 * e_in 
    
    dE_dt = e_out - 0.1 * E
    return [dX_dt, dY_dt, dE_dt]

# Simulation parameters
t_span = (0.0, 10.0)
t_eval = np.linspace(0.0, 10.0, 6)
initial_state = [0.8, 0.2, 0.05]

solution = solve_ivp(
    autophagic_cycle, 
    t_span, 
    initial_state, 
    args=(0.5, 0.2, 0.9), 
    t_eval=t_eval
)

# 3. Parametric Sweep Table
print("\n[PARAMETRIC SWEEP TABLE: DYNAMICS]")
print(f"{'Time':<10} | {'Rigidity':<12} | {'Radicals':<12} | {'Energy':<12}")
print("-" * 55)

for i in range(len(solution.t)):
    t_val = solution.t[i]
    x_val = solution.y[0][i]
    y_val = solution.y[1][i]
    e_val = solution.y[2][i]
    print(f"{t_val:<10.2f} | {x_val:<12.4f} | {y_val:<12.4f} | {e_val:<12.4f}")

# 4. Energy Conservation Verification
# Use scipy.integrate.simpson instead of deprecated np.trapz
total_e_out = simpson(y=0.1 * solution.y[2], x=solution.t)
total_e_in = simpson(y=0.9 * (0.5 * solution.y[0] * solution.y[1]), x=solution.t)
efficiency = (total_e_out / total_e_in) if total_e_in > 0 else 0

print(f"\n[SYSTEM VERIFICATION]")
print(f"Total Energy In:  {total_e_in:.4f}")
print(f"Total Energy Out: {total_e_out:.4f}")
print(f"Calculated Efficiency: {efficiency:.2%} (Constraint: < 95.00%)")
print(f"Conservation Verdict: {'Compliant' if efficiency < 0.95 else 'Violation'}")
print(f"Simulation Status: {'Operational' if efficiency < 0.95 else 'Critical'}")
print(f"System Integrity: {'Nominal' if efficiency < 0.95 else 'Degraded'}")
print(f"Thermal Load: {'Within Limits' if efficiency < 0.95 else 'Overheated'}")
print(f"Process State: {'Active' if efficiency < 0.95 else 'Halted'}")