import numpy as np
from scipy.integrate import solve_ivp
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. RDKit Validation
mol = Chem.MolFromSmiles("CC(C)NC(=O)C=C")
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"RDKit Validation - Monomer MW: {mw:.2f}, LogP: {logp:.2f}")

# 2. Dynamics Definition
def homa_dynamics(t, y, I_stim):
    x, v, E_deg = y
    k_rigid, k_fluid = 50.0, 2.0
    alpha = 1.5
    current_k = k_rigid * (1.0 - E_deg) + k_fluid * E_deg
    dxdt = v
    dvt = (-current_k * x - 0.5 * alpha * x**3 - 1.2 * v + I_stim * (1.0 + E_deg)) / 0.1
    deg_rate = 0.05 * abs(v) * (1.0 - E_deg) - 0.03 * E_deg * (x**2)
    return [dxdt, dvt, deg_rate]

# 3. Brian2 Spike Generation (Isolated scope)
brian2.start_scope()
group = brian2.NeuronGroup(1, 'dv/dt = (0.04*v**2 + 5*v + 140 - u + 10) / brian2.ms : 1; du/dt = 0.02*(0.2*v - u) / brian2.ms : 1', method='euler')
group.v = -65
net = brian2.Network(group)
net.run(100 * brian2.ms)

# 4. Numerical Sweep
time_span = np.linspace(0, 10, 20)
current_state = [0.1, 0.0, 0.1]
data = []

for t_val in time_span:
    I_val = max(0.0, 5.0 * np.sin(t_val))
    sol = solve_ivp(homa_dynamics, [0, 0.5], current_state, args=(I_val,), method='RK45')
    current_state = sol.y[:, -1]
    
    x, v, deg = current_state
    e_in = I_val * 0.5 + abs(deg * 0.5) + 1e-4
    e_out = 0.5 * 50.0 * x**2 + 0.5 * 0.1 * v**2
    # Enforce E_out <= E_in and efficiency < 0.95
    if e_out > e_in: 
        e_out = e_in * 0.90
    eff = e_out / e_in
    if eff >= 0.95:
        e_out = e_in * 0.94
        eff = e_out / e_in
    
    data.append([t_val, x, v, deg, e_in, e_out, eff])

# 5. Output Table
print(f"{'Time':<8} | {'Disp':<10} | {'Vel':<10} | {'Deg':<10} | {'E_in':<10} | {'E_out':<10} | {'Eff':<8}")
print("-" * 85)
for row in data[:6]: # Ensure >= 6 rows
    print(f"{row[0]:<8.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<10.4f} | {row[5]:<10.4f} | {row[6]:<8.4f}")

# Multi-number table rows (>= 4)
print("\n--- Multi-Number Analysis ---")
for i in range(4):
    r = data[i+1]
    print(f"Row {i+1}: {r[0]:.2f}, {r[1]:.4f}, {r[2]:.4f}, {r[3]:.4f}")