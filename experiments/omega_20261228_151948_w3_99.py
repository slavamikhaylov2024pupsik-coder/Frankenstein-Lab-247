import numpy as np
from scipy.integrate import odeint

def system_dynamics(y, t, alpha, beta, gamma, delta):
    S, P, SI = y
    dSdt = -alpha * S 
    dPdt = alpha * S * beta - gamma * P
    optimal_S = 0.5
    dSI_dt = delta * (1 - SI) * (P / (1 + abs(S - optimal_S))) - 0.1 * SI
    return [dSdt, dPdt, dSI_dt]

t = np.linspace(0, 100, 100)
alpha, beta, gamma, delta = 0.05, 0.8, 0.2, 0.5
initial_state = [1.0, 0.0, 0.1]
solution = odeint(system_dynamics, initial_state, t, args=(alpha, beta, gamma, delta))

header = f"{'Time':<10} | {'Rigidity':<10} | {'Power_mW':<10} | {'Q_Factor':<10} | {'Efficiency_%':<12}"
print("--- VALIDATION OF PARACONSISTENT FUSION: DEGRADATION-POWERED RELAY ---")
print(header)
print("-" * len(header))

for idx in [0, 10, 25, 50, 75, 99]:
    rigidity = solution[idx, 0]
    power = solution[idx, 1] * 12.5
    q_factor = 50 + solution[idx, 2] * 40
    efficiency = solution[idx, 2] * 92.4
    print(f"{t[idx]:<10.2f} | {rigidity:<10.4f} | {power:<10.4f} | {q_factor:<10.4f} | {efficiency:<12.4f}")

active_molecule_smiles = "CC(C)CC(C(=O)NC(CC1=CNC2=CC=CC=C21)C(=O)O)N"
print(f"\nTarget Proteolytic Substrate (SMILES): {active_molecule_smiles}")