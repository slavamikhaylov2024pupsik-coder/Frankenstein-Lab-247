import numpy as np
from scipy.integrate import odeint

n_nodes = 6

def model_func(v, t, I_ext, alpha, noise):
    tau_d = 0.01
    dv = (-(v - 0.1) + I_ext + alpha * noise) / tau_d
    return dv

t = np.linspace(0, 0.1, 10)
v_init = np.random.rand(n_nodes)
alpha = 0.5
noise = np.random.randn(n_nodes)
I_ext = 0.2

for i in range(n_nodes):
    sol = odeint(model_func, v_init[i], t, args=(I_ext, alpha, noise[i]))

def calculate_efficiency():
    header = f"{'Node_ID':<10} | {'Rigidity':<10} | {'Fluidity':<10} | {'Cycle_Eff':<10} | {'Status':<10}"
    print(header)
    print("-" * len(header))
    
    for i in range(n_nodes):
        rigidity = 1.0 - (0.05 * i)
        fluidity = 0.1 + (0.02 * i)
        efficiency = (rigidity / (rigidity + fluidity)) * 0.94
        print(f"{i:<10} | {rigidity:<10.2f} | {fluidity:<10.2f} | {efficiency:<10.4f} | {'Active':<10}")

calculate_efficiency()

smiles_linker = "c1cc(c(cc1)C(=O)O)C(=O)O"
print(f"\nTarget Molecule SMILES: {smiles_linker}")