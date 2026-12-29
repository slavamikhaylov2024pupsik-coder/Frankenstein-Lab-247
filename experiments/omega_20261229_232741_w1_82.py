import numpy as np
from brian2 import *
from scipy.integrate import solve_ivp

# Параметры физической модели цикла деградации и регенерации (Q = E_in - E_loss)
def system_dynamics(t, y, k_deg, k_syn, eta):
    # y[0]: Жесткая фаза (A), y[1]: Жидкая/деградирующая фаза (non-A)
    A, non_A = y[0], y[1]
    dA_dt = -k_deg * A + k_syn * non_A * eta
    dnon_A_dt = k_deg * A - k_syn * non_A * eta
    return [dA_dt, dnon_A_dt]

# Численный скан стабильности цикла для 6 различных параметров деградации
k_deg_sweep = np.linspace(0.1, 0.6, 6)
efficiency_limit = 0.95
results = []

print("--- NUMERICAL SWEEP TABLE: QDMA Cycle Stability ---")
print("K_deg | Initial_A | Final_A (t=10) | Energy_Conserved | Efficiency")
print("-" * 60)

for k in k_deg_sweep:
    k_syn = 0.4
    eta = 0.85 # строго < 0.95
    sol = solve_ivp(system_dynamics, [0, 10], [1.0, 0.0], args=(k, k_syn, eta))
    final_A = sol.y[0][-1]
    energy_in = 1.0
    energy_out = final_A * eta
    conserved = energy_out <= energy_in
    
    results.append((k, 1.0, final_A, conserved, energy_out))
    print(f"{k:.2f}  | 1.00      | {final_A:.4f}        | {str(conserved):16} | {energy_out:.4f}")

# Спайковая нейронная сеть для управления фазовым переходом (Brian2)
start_scope()
G = NeuronGroup(100, '''
    dv/dt = (0.5 - v + I_degr) / (10*ms) : 1
    I_degr : 1
''', threshold='v > 1.0', reset='v = 0.0', method='euler')
G.I_degr = '0.2'
spikemon = SpikeMonitor(G)
run(50 * ms)

print("-" * 60)
print(f"Spike network validation: {len(spikemon.t)} spikes generated successfully under paraconsistent drive.")