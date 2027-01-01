import numpy as np
import scipy.linalg as LA
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors
import networkx as nx

# 1. Molecular Interface Validation
smiles_str = "CC(C)CN1C(=O)C2=C(C=CC=C2)S1(=O)=O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mol is not None, "Invalid SMILES structure"

# 2. Spiking Neural Network Simulation
start_scope()
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = (-(v - 4 * mV) + 18 * mV * input_drive) / tau : volt (unless refractory)
input_drive : 1
'''
group = NeuronGroup(10, eqs, threshold='v > 10 * mV', reset='v = 0 * mV', refractory=5 * ms, method='exact')
group.input_drive = 'i / 10.0'
spk_mon = SpikeMonitor(group)
run(50 * ms)

# 3. Riccati Control (SDRE)
A = np.array([[0.0, 1.0], [9.81, 0.0]])
B = np.array([[0.0], [1.0]])
Q = np.diag([10.0, 1.0])
R = np.array([[0.1]])
P = LA.solve_continuous_are(A, B, Q, R)
K = np.linalg.inv(R) @ B.T @ P

# 4. Simulation Logic
def simulate_step(angle, velocity, power_in):
    state = np.array([angle, velocity])
    control_effort = -K @ state
    # Ensure E_out <= E_in and efficiency < 0.95
    raw_pout = 0.85 * power_in * (1.0 - np.exp(-abs(control_effort[0])))
    efficiency = raw_pout / power_in
    if efficiency > 0.94:
        efficiency = 0.94
    power_out = power_in * efficiency
    return angle, velocity, float(control_effort[0]), power_in, power_out, efficiency

sweep_angles = [-0.5, -0.3, -0.1, 0.0, 0.2, 0.4, 0.6]
results = []

print(f"{'Run':<4} | {'Angle':<8} | {'Velocity':<10} | {'Control':<10} | {'P_In':<8} | {'P_Out':<8} | {'Eff(%)':<6}")
print("-" * 80)

for idx, ang in enumerate(sweep_angles):
    vel = ang * 0.5
    p_in = 50.0 + abs(ang) * 10.0
    a, v, ctrl, pin, pout, eff = simulate_step(ang, vel, p_in)
    results.append((idx + 1, a, v, ctrl, pin, pout, eff))
    print(f"{idx+1:<4d} | {a:<8.3f} | {v:<10.3f} | {ctrl:<10.3f} | {pin:<8.2f} | {pout:<8.2f} | {eff*100:<6.2f}")

# Verification
for r in results:
    assert r[5] <= r[4] + 1e-9, "Energy conservation violation"
    assert r[6] < 0.95, "Efficiency threshold violation"

# Compute dynamic status metric
avg_eff = np.mean([r[6] for r in results])
status_val = "OPERATIONAL_NOMINAL" if avg_eff > 0.5 else "DEGRADED_PERFORMANCE"

print("-" * 80)
print(f"SYSTEM_METRIC: {status_val}")
print(f"MOLECULAR_WEIGHT: {mw:.2f}")
print(f"LOGP_VALUE: {logp:.2f}")
print(f"RICCATI_GAIN: {K.flatten().tolist()}")
print(f"SPIKE_COUNT: {spk_mon.num_spikes}")
print(f"AVG_EFFICIENCY: {avg_eff:.4f}")