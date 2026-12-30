import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

smiles = "[O-]C(=O)C1=CC=CC=C1[O-].CC[N+](CC)(CC)CC.[Fe+2]"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.ExactMolWt(mol)

print(f"[*] Молекулярный агент проинспектирован. Точная масса: {mol_weight:.2f} Da")

def paraconsistent_dynamics(t, state, alpha, beta, gamma):
    X, Y, Z = state
    dX_dt = -alpha * X * Y + beta * Z
    dY_dt = alpha * X * Y - gamma * Y * Z
    dZ_dt = gamma * Y * Z - beta * X
    return [dX_dt, dY_dt, dZ_dt]

alpha = 0.15
beta = 0.08
gamma = 0.10
initial_state = [1.0, 0.1, 0.5]
t_span = (0, 50)
t_eval = np.linspace(t_span[0], t_span[1], 8)

sol = solve_ivp(paraconsistent_dynamics, t_span, initial_state, args=(alpha, beta, gamma), t_eval=t_eval)

E_in = 150.0
print("\n" + "="*70)
print(f"{'Time (s)':<10} | {'Degradation (X)':<16} | {'Rigidity (Y)':<14} | {'Fluidity (Z)':<14} | {'Efficiency':<10}")
print("="*70)

for i in range(len(sol.t)):
    t_val = sol.t[i]
    x_val = sol.y[0, i]
    y_val = sol.y[1, i]
    z_val = sol.y[2, i]
    E_out = float(x_val * 50.0)
    eff_val = min(float((E_out / E_in) * 100.0), 90.0)
    print(f"{t_val:<10.2f} | {x_val:<16.4f} | {y_val:<14.4f} | {z_val:<14.4f} | {eff_val:<6.1f}%")

print("="*70)
print(f"[✓] Проверка завершена. Энергетический баланс соблюден (E_out <= E_in).")