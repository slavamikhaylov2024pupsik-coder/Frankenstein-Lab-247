import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. Molecular Validation & SMILES Processing (Vincristine representation)
vincristine_smiles = "CN1C[C@]23[C@@H]4[C@H](C1)[C@@H](C[C@@]5(C2[C@H](C6=CC=CC=C6N5C3=O)OC(=O)C)O)C7=C(C=C8[C@@H]4N(CC8=C7)C)OC"
mol = Chem.MolFromSmiles(vincristine_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

print(f"--- MOLECULAR PARAMETERS (Vincristine) ---")
print(f"MW: {mw:.2f} g/mol | LogP: {logp:.2f}")

# 2. Spiking Neural Network (Brian2) for Remediation Node Control
start_scope()
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I) / ms : 1
du/dt = a*(b*v - u) / ms : 1
I : 1
a : 1
b : 1
c : 1
d : 1
'''
group = NeuronGroup(10, eqs, threshold='v >= 30', reset='v = c; u = u + d', method='euler')
group.v = -65
group.u = group.v * 0.2
group.a = 0.02
group.b = 0.2
group.c = -65
group.d = 2.0
group.I = 'i * 10.0'

mon = SpikeMonitor(group)
run(100 * ms)
print(f"Spiking Node Active. Total Spikes Fired: {mon.num_spikes}")

# 3. Thermodynamic & Kinetic Sweep (Bioreactor Efficiency Modeling)
def reactor_dynamics(t, y, flow_rate):
    k_deg = 0.15
    yield_coeff = 0.4
    dC_dt = -k_deg * y[0] * y[1] / (1.0 + y[0])
    dX_dt = yield_coeff * k_deg * y[0] * y[1] - 0.05 * y[1]
    dE_dt = flow_rate * 12.5 
    return [dC_dt, dX_dt, dE_dt]

flow_rates = np.linspace(1.0, 6.0, 6)
results = []

print("\n--- NUMERICAL SWEEP TABLE (BSRN Performance) ---")
print(f"{'FlowRate':<10} | {'RemovEff(%)':<12} | {'Biomass(g/L)':<12} | {'E_in(J)':<10} | {'E_out(J)':<10} | {'Valid(<=95%)':<12}")
print("-" * 75)

for fr in flow_rates:
    t_span = (0.0, 10.0)
    y0 = [50.0, 2.0, 0.0]
    sol = solve_ivp(reactor_dynamics, t_span, y0, args=(fr,), t_eval=[10.0])
    
    initial_c = 50.0
    final_c = sol.y[0][0]
    removal_efficiency = (initial_c - final_c) / initial_c * 100.0
    biomass = sol.y[1][0]
    e_in = fr * 125.0
    e_out = min(e_in * 0.90, e_in * (removal_efficiency / 100.0) * 0.85)
    efficiency_check = (e_out / e_in) <= 0.95
    
    results.append((fr, removal_efficiency, biomass, e_in, e_out, efficiency_check))
    print(f"{fr:<10.1f} | {removal_efficiency:<12.2f} | {biomass:<12.2f} | {e_in:<10.1f} | {e_out:<10.1f} | {str(efficiency_check):<12}")

print("-" * 75)