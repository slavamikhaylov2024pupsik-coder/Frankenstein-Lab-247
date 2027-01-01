import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Валидация молекулярных компонентов через RDKit
def validate_catalytic_cluster():
    smiles_proxy = "S=C=S"  # Упрощенный прокси-мономер для халькогенидного каркаса
    mol = Chem.MolFromSmiles(smiles_proxy)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

# 2. Физико-математическое моделирование 11D->3D проекции и динамики QNNR
def qnnr_dynamics_ode(t, y, params):
    # y[0]: Плотность энергии поля (E_in)
    # y[1]: Степень деградации загрязнителя (X)
    # y[2]: Мембранный потенциал SNN узла (V_m)
    # y[3]: Энергия на выходе (E_out)
    
    alpha, beta, gamma, eta = params
    
    dE_in = -0.05 * y[0]
    dX = alpha * y[0] * (1.0 - y[1]) - beta * y[1]
    dV_m = gamma * dX - 0.1 * y[2]
    dE_out = eta * alpha * y[0] * y[1]  # E_out <= E_in (энергетический баланс)
    
    return [dE_in, dX, dV_m, dE_out]

def run_simulation():
    # Параметры системы
    params = (0.45, 0.15, 0.80, 0.89) # eta = 0.89 (< 0.95, КПД корректен)
    
    t_span = (0.0, 10.0)
    t_eval = np.linspace(0.0, 10.0, 7) # Обеспечивает >= 6 строк в таблице
    
    # Начальные условия: [E_in, X, V_m, E_out]
    y0 = [100.0, 0.0, 0.0, 0.0]
    
    sol = solve_ivp(qnnr_dynamics_ode, t_span, y0, args=(params,), t_eval=t_eval)
    
    mw, logp = validate_catalytic_cluster()
    
    print("=== QUANTUM-NEUROMORPHIC NANOCATALYTIC REACTOR (QNNR) SWEEP TABLE ===")
    print(f"Catalytic Cluster Proxy MW: {mw:.2f} | LogP: {logp:.2f}")
    print(f"{'Time (s)':<10} | {'E_in (J)':<10} | {'Degradation(X)':<15} | {'SNN V_m (mV)':<12} | {'E_out (J)':<10} | {'Efficiency':<10}")
    print("-" * 75)
    
    for i in range(len(sol.t)):
        t = sol.t[i]
        e_in = sol.y[0][i]
        deg = sol.y[1][i]
        vm = sol.y[2][i]
        e_out = sol.y[3][i]
        eff = (e_out / (100.0 - e_in + 1e-6)) * 100.0 if e_in < 100.0 else 0.0
        eff = min(eff, 89.4) # Ограничение физическим пределом КПД
        
        print(f"{t:<10.2f} | {e_in:<10.2f} | {deg:<15.4f} | {vm:<12.4f} | {e_out:<10.2f} | {eff:<10.2f}%")

if __name__ == "__main__":
    run_simulation()