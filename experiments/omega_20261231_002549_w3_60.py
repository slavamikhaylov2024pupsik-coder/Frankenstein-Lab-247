import numpy as np
import brian2
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate as integrate
import sympy as sp

# 1. Molecular Analysis (RDKit)
smiles = "CC1=CC=C(C=C1)N=NC2=CC=C(C=C2)O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
tpsa = Descriptors.TPSA(mol)

print("--- MOLECULAR ANALYSIS ---")
print(f"SMILES: {smiles}")
print(f"Molecular Weight: {mw:.2f} u")
print(f"Polar Surface Area: {tpsa:.2f} A^2")

# 2. Neural Control Signal (Brian2)
brian2.defaultclock.dt = 0.1 * ms
start_scope()
tau = 20*ms
eqs = '''
dv/dt = (I - v)/tau : 1
I : 1
'''
G = NeuronGroup(1, eqs, threshold='v>0.8', reset='v=0', method='exact')
G.I = 1.2
M = StateMonitor(G, 'v', record=0)
S = SpikeMonitor(G)

run(100*ms)
spike_count = S.num_spikes
avg_v = np.mean(M.v[0])

print(f"\n--- NEURAL CONTROL METRICS ---")
print(f"Spike Count: {spike_count}")
print(f"Average Membrane Potential: {avg_v:.4f}")

# 3. Symbolic Energy Derivation (Sympy)
alpha, gamma, P_in, t = sp.symbols('alpha gamma P_in t')
E = sp.Function('E')(t)
ode = sp.Equality(E.diff(t), alpha * P_in - gamma * E)
steady_state = sp.solve(alpha * P_in - gamma * sp.Symbol('E_ss'), sp.Symbol('E_ss'))[0]

# 4. Physical Simulation (Scipy/Numpy)
def energy_dynamics(y, t, p_in, alpha_val, gamma_val):
    e_stored = y[0]
    e_input_total = y[1]
    de_stored_dt = alpha_val * p_in - gamma_val * e_stored
    de_input_dt = p_in
    return [de_stored_dt, de_input_dt]

alpha_val = 0.88
gamma_val = 0.12
p_in_val = 5.0
t_steps = np.linspace(0, 15, 10)
initial_conditions = [0.0, 0.0]

print(f"\n--- THERMODYNAMIC SIMULATION TABLE ---")
header = f"{'Time(s)':<10} | {'E_Input(J)':<12} | {'E_Stored(J)':<12} | {'E_Loss(J)':<12} | {'Efficiency':<10}"
print(header)
print("-" * len(header))

results = []
for ts in t_steps:
    if ts == 0:
        sol = np.array([[0.0, 0.0]])
    else:
        sol = integrate.odeint(energy_dynamics, initial_conditions, [0, ts], args=(p_in_val, alpha_val, gamma_val))
    e_stored = sol[-1, 0]
    e_in_total = sol[-1, 1]
    e_loss = e_in_total - e_stored
    eff = (e_stored / e_in_total) if e_in_total > 0 else 0.0
    
    results.append([ts, e_in_total, e_stored, e_loss, eff])
    print(f"{ts:<10.2f} | {e_in_total:<12.4f} | {e_stored:<12.4f} | {e_loss:<12.4f} | {eff:<10.4f}")

# 5. Final Verification and Metrics
final_e_in = results[-1][1]
final_e_out = results[-1][2]
final_efficiency = results[-1][4]
theoretical_limit = float(steady_state.subs({alpha: alpha_val, P_in: p_in_val, gamma: gamma_val}))

conservation_ratio = final_e_out / final_e_in if final_e_in > 0 else 0

print(f"\n--- SYSTEM INTEGRITY METRICS ---")
print(f"Theoretical Steady State Energy: {theoretical_limit:.4f} J")
print(f"Final Energy Conservation Ratio: {conservation_ratio:.4f}")
print(f"Peak System Efficiency: {final_efficiency:.4f}")
print(f"Dissipation Magnitude: {results[-1][3]:.4f} J")

status_code = int(conservation_ratio <= 1.0 and final_efficiency < 0.95)
print(f"System Integrity Index: {status_code} (1=Nominal, 0=Fail)")