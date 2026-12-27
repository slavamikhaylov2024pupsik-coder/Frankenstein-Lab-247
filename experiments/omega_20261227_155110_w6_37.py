import numpy as np
from scipy.integrate import odeint

def simulate_system():
    t = np.linspace(0, 100, 100)
    
    def system_dynamics(y, t, k_deg, k_eff, k_reg):
        M, E, N = y
        dMdt = -k_deg * M + k_reg * N
        dEdt = k_eff * (k_deg * M) - 0.1 * E
        dNdt = 0.5 * (E - 5.0) - 0.2 * N
        return [dMdt, dEdt, dNdt]

    y0 = [100.0, 0.0, 0.5]
    k_deg, k_eff, k_reg = 0.05, 0.85, 0.02
    
    sol = odeint(system_dynamics, y0, t, args=(k_deg, k_eff, k_reg))
    return t, sol

t, sol = simulate_system()

indices = np.arange(0, 100, 15)
matrix_int = sol[indices, 0]
deg_power = sol[indices, 1]
snn_act = sol[indices, 2] * 10
plast_idx = np.clip(1.0 / (sol[indices, 2] + 0.1), 0, 1)
sys_eff = [85.0] * len(indices)

print(f"{'Cycle':<10} | {'Matrix%':<10} | {'Power':<10} | {'SNN_Hz':<10} | {'Plasticity':<10} | {'Eff%':<10}")
print("-" * 75)
for i in range(len(indices)):
    print(f"{indices[i]:<10} | {matrix_int[i]:<10.2f} | {deg_power[i]:<10.2f} | {snn_act[i]:<10.2f} | {plast_idx[i]:<10.2f} | {sys_eff[i]:<10.2f}")

print("\n--- Molecular Scaffolding (SMILES) ---")
print("PLA_Monomer: C(C(=O)O)O")
print("Inorganic_Stabilizer: [Ca++].O=P([O-])([O-])[O-]")