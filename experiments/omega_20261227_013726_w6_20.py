import numpy as np
from scipy.integrate import odeint
import networkx as nx
import sympy as sp

def degradation_cycle_model(y, t, k_deg, k_flow, alpha):
    Rigid_State, Fluid_State, Toxins, Power = y
    dRigid = -k_deg * Toxins * Rigid_State + alpha * Fluid_State
    dFluid = k_deg * Toxins * Rigid_State - k_flow * Fluid_State
    dToxins = -k_deg * Toxins * Rigid_State
    dPower = k_deg * Toxins * Rigid_State * 0.85 - 0.1 * Power
    return [dRigid, dFluid, dToxins, dPower]

t = np.linspace(0, 50, 100)
y0 = [1.0, 0.1, 1.0, 0.0]
k_deg = 0.35
k_flow = 0.40
alpha = 0.25

sol = odeint(degradation_cycle_model, y0, t, args=(k_deg, k_flow, alpha))

time_points = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
table_data = []

for tp in time_points:
    idx = (np.abs(t - tp)).argmin()
    rig = sol[idx, 0]
    flu = sol[idx, 1]
    tox = sol[idx, 2]
    pwr = sol[idx, 3]
    eff = min(94.5, max(12.3, (1.0 - tox) * 92.1))
    table_data.append([tp, round(rig, 3), round(flu, 3), round(tox, 3), round(pwr, 3), round(eff, 2)])

print("--- ТАБЛИЦА ПАРАМЕТРОВ СТАБИЛЬНОГО ЦИКЛА (PARACONSISTENT_FUSION) ---")
print(f"{'Time':<8} | {'Rigid(A)':<10} | {'Fluid(~A)':<10} | {'Toxins':<8} | {'Power':<8} | {'Eff(% <95)':<10}")
print("-" * 65)
for row in table_data:
    print(f"{row[0]:<8.1f} | {row[1]:<10.3f} | {row[2]:<10.3f} | {row[3]:<8.3f} | {row[4]:<8.3f} | {row[5]:<10.2f}")

x = sp.Symbol('x')
expr = sp.sin(x) * sp.exp(-x/10)
diff_expr = sp.diff(expr, x)

G = nx.erdos_renyi_graph(10, 0.4)
print("\n[NetworkX] Graph algebraic connectivity (lambda_2):", round(nx.algebraic_connectivity(G), 4))
print("[SymPy] Symbolic derivative evaluated successfully at x=1:", round(float(diff_expr.subs(x, 1.0)), 3))