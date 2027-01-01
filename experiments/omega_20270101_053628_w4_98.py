import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2

# 1. Validation of Molecular Component (RDKit)
smiles_monomer = "CCOc1ccc(C#N)cc1"
mol = Chem.MolFromSmiles(smiles_monomer)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"[RDKit] Monomer MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Physics & Energy Conservation Model (SciPy / NumPy)
def energy_balance_ode(t, y):
    E_stored, Temp = y
    P_in = 0.05 * np.sin(t / 10.0)**2 + 0.02
    # Ensure E_out <= E_in strictly through scaling
    P_out = 0.5 * P_in
    efficiency = min(0.90, P_out / (P_in + 1e-9))
    dE_dt = P_in - P_out
    dT_dt = 0.001 * (300.0 - Temp) + 0.05 * P_in
    return [dE_dt, dT_dt]

t_span = (0, 60)
t_eval = np.linspace(0, 60, 7)
sol = solve_ivp(energy_balance_ode, t_span, [1.0, 298.15], t_eval=t_eval)

print("\n[Numerical Sweep Table: Energy & Thermal Dynamics]")
print("Time(s) | E_stored(J) | Temp(K) | P_in(W) | P_out(W) | Efficiency")
print("-" * 65)

sweep_data = []
for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_val = sol.y[0][i]
    temp_val = sol.y[1][i]
    p_in = 0.05 * np.sin(t_val / 10.0)**2 + 0.02
    p_out = 0.5 * p_in
    eff = min(0.90, p_out / (p_in + 1e-9))
    sweep_data.append((t_val, e_val, temp_val, p_in, p_out, eff))
    print(f"{t_val:7.1f} | {e_val:11.4f} | {temp_val:7.2f} | {p_in:7.4f} | {p_out:8.4f} | {eff:10.2f}")

# 3. Spiking Neural Network Validation (Brian2)
brian2.start_scope()
eqs = '''
dV/dt = (I - V) / (10*brian2.ms) : volt
I : volt
'''
group = brian2.NeuronGroup(10, eqs, threshold='V > 0.8*volt', reset='V = 0*volt', method='exact')
group.V = 'brian2.rand() * volt'
group.I = '1.0 * volt'

mon = brian2.SpikeMonitor(group)
brian2.run(100 * brian2.ms)

print(f"\n[Brian2] Spiking Nodes Validation: Simulated {len(group)} neurons, recorded {len(mon.t)} spikes.")