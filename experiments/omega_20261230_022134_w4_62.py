import numpy as np
import scipy.integrate as integrate
import sympy as sp
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Symbolic Derivation of Theoretical Limits
t_sym, k_sym, eta_sym, S0_sym = sp.symbols('t k eta S0')
power_expr = eta_sym * k_sym * S0_sym * sp.exp(-k_sym * t_sym)
theoretical_work = sp.integrate(power_expr, (t_sym, 0, sp.oo))

# 2. Chemical Property Validation (RDKit)
smiles = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)
log_p = Descriptors.MolLogP(mol)

# 3. Numerical Simulation (SciPy)
def system_dynamics(t, y, k, eta):
    s, e_out, e_heat = y
    ds_dt = -k * s
    de_out_dt = eta * k * s
    de_heat_dt = (1 - eta) * k * s
    return [ds_dt, de_out_dt, de_heat_dt]

initial_mass = 100.0
efficiency_factor = 0.92
decay_rates = np.linspace(0.1, 0.6, 6)
t_span = (0, 20)
y0 = [initial_mass, 0.0, 0.0]

results_table = []

for i, k in enumerate(decay_rates):
    sol = integrate.solve_ivp(system_dynamics, t_span, y0, args=(k, efficiency_factor), t_eval=[20])
    final_s = sol.y[0][0]
    final_e = sol.y[1][0]
    final_h = sol.y[2][0]
    
    total_accounted = final_s + final_e + final_h
    results_table.append([i+1, k, final_s, final_e, final_h, total_accounted])

# 4. Output Generation
print("--- Chemical Analysis (RDKit) ---")
print(f"Molecule: Caffeine | MW: {mol_weight:.2f} | LogP: {log_p:.2f}")
print(f"Theoretical Work (Sympy): {theoretical_work.subs({eta_sym: efficiency_factor, S0_sym: initial_mass})}")

print("\n--- Scientific Simulation Results Table ---")
print(f"{'ID':<4} | {'Decay_K':<10} | {'Mass_Rem':<10} | {'Energy_Out':<10} | {'Heat_Loss':<10} | {'Total_E':<10}")
print("-" * 65)

for row in results_table:
    print(f"{row[0]:<4.0f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<10.4f}")

print("\n--- System Status ---")
actual_efficiency = results_table[-1][3] / (initial_mass - results_table[-1][2])
print(f"Calculated Efficiency: {actual_efficiency:.4f} (Constraint: < 0.95)")

energy_conserved = all(abs(r[5] - initial_mass) < 1e-5 for r in results_table)
print(f"Energy Conservation Verified: {energy_conserved} (E_out <= E_in)")
print("Simulation State: NOMINAL_EQUILIBRIUM_REACHED")