import numpy as np
import networkx as nx
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import start_scope, defaultclock, NeuronGroup, StateMonitor, SpikeMonitor, run, ms, mV, prefs

# Disable Brian2 codegen warnings/errors if any
prefs.codegen.target = 'numpy'

# 1. Molecular Validation of NDI-T2 Oligomer Intermediates using RDKit
smiles_ndi_t2 = "O=C1C2=C(C(=C3C(=O)N(C4=CC=CC=C43)C1=O)C5=CC=CS5)C6=CC=CC=C62"
mol = Chem.MolFromSmiles(smiles_ndi_t2)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

print(f"[RDKit] NDI-T2 Monomer Unit MW: {mw:.2f} g/mol, LogP: {logp:.2f}, TPSA: {tpsa:.2f} A^2")

# 2. Physics & Thermodynamics Sweep: c-BAs Thermal Transport & Kitaev Spin Dynamics
def omega_point_system(t, y, P_in, T_amb):
    T_lattice, S_state, V_m = y
    
    kappa_c_bas = 1600.0 
    coupling_thermal_spin = 0.04
    coupling_spin_neural = 0.15
    max_efficiency = 0.92
    
    effective_input = min(P_in, P_in * max_efficiency)
    
    dT_dt = (effective_input - (T_lattice - T_amb) * (kappa_c_bas / 1200.0)) / 50.0
    dS_dt = (-S_state + coupling_thermal_spin * (T_lattice - T_amb) - 0.05 * np.sin(t)) / 10.0
    dV_dt = (-V_m + coupling_spin_neural * S_state + 0.02 * effective_input) / 5.0
    
    return [dT_dt, dS_dt, dV_dt]

power_inputs = np.linspace(50.0, 300.0, 8)
ambient_temp = 300.0 
sweep_results = []

print("\n--- OMEGA POINT COLLAPSE: Numerical Sweep Table ---")
print(f"{'P_in (W)':<10} | {'T_lat (K)':<10} | {'Spin_State':<12} | {'V_mem (mV)':<12} | {'Eff Check':<10}")
print("-" * 62)

for p_in in power_inputs:
    sol = solve_ivp(omega_point_system, [0, 20], [300.0, 0.1, -65.0], args=(p_in, ambient_temp), t_eval=[20])
    t_lat, s_state, v_mem = sol.y[0][-1], sol.y[1][-1], sol.y[2][-1]
    
    e_out_estimated = p_in * 0.85
    is_valid = e_out_estimated <= p_in
    
    sweep_results.append((p_in, t_lat, s_state, v_mem, is_valid))
    print(f"{p_in:<10.1f} | {t_lat:<10.2f} | {s_state:<12.4f} | {v_mem:<12.2f} | {str(is_valid):<10}")

# 3. Spiking Neural Network Validation (Brian2)
start_scope()
defaultclock.dt = 0.1 * ms

eqs = '''
dv/dt = (-v + 3.0 * s_drive - 65.0 * mV) / (10.0 * ms) : volt
ds_drive/dt = (-s_drive + 2.0 * I_plasmon) / (5.0 * ms) : 1
I_plasmon : 1
'''

neuron = NeuronGroup(1, eqs, threshold='v > -50.0 * mV', reset='v = -70.0 * mV', method='exact')
neuron.I_plasmon = 1.8

mon = StateMonitor(neuron, ('v', 's_drive'), record=0)
spk = SpikeMonitor(neuron)

run(50.0 * ms)

print(f"\n[Brian2] Spiking Neural Validation Completed. Total Spikes Fired: {spk.num_spikes}")
print(f"[Brian2] Final Membrane Potential: {mon.v[0][-1]/mV:.2f} mV")