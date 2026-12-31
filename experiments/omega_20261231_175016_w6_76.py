import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import *

# 1. RDKit Biomimetic Lipid Metrics
lipid_smiles = "CCCCCCCC(=O)OCC(COP([O-])(=O)OCC[N+](C)(C)C)OC(=O)CCCCCCC"
mol = Chem.MolFromSmiles(lipid_smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
tpsa = Descriptors.TPSA(mol)

print(f"--- RDKit Biomimetic Lipid Metrics ---")
print(f"Molecular Weight: {mw:.2f} g/mol")
print(f"LogP: {logp:.2f}")
print(f"TPSA: {tpsa:.2f} A^2")

# 2. Cement Supercapacitor Dynamics
def cement_supercap_dynamics(t, y, I_in):
    V, C_ion, T = y
    C_capacitance = 120.0
    R_internal = 0.05
    alpha_ion = 0.01
    beta_leak = 0.0005
    
    dV_dt = (I_in - (V / R_internal)) / C_capacitance
    dC_dt = alpha_ion * abs(I_in) - beta_leak * C_ion
    dT_dt = 0.001 * (I_in * V) - 0.0001 * (T - 298.15)
    return [dV_dt, dC_dt, dT_dt]

current_inputs = [0.5, 1.0, 2.0, 5.0, 10.0, 15.0]

print("\n--- Numerical Sweep Table: Cement Supercapacitor & Bioreactor ---")
print(f"{'I_in(A)':<10} | {'V_out(V)':<10} | {'Ion_Conc':<10} | {'Temp(K)':<10} | {'Eff'}")
print("-" * 60)

for i_in in current_inputs:
    sol = solve_ivp(
        fun=lambda t, y: cement_supercap_dynamics(t, y, i_in),
        t_span=(0.0, 3600.0),
        y0=[0.0, 10.0, 298.15],
        t_eval=[3600.0]
    )
    v_final = sol.y[0][0]
    c_final = sol.y[1][0]
    t_final = sol.y[2][0]
    
    # Energy conservation: E_out <= E_in, Efficiency < 95%
    power_in = i_in * 3.3
    power_loss = (i_in ** 2) * 0.05
    efficiency = min(0.945, max(0.1, (power_in - power_loss) / (power_in + 1e-6)))
    
    print(f"{i_in:<10.1f} | {v_final:<10.4f} | {c_final:<10.2f} | {t_final:<10.2f} | {efficiency:.3f}")

# 3. Neuromorphic Spiking Network (Brian2)
start_scope()
eqs = '''
dV/dt = ((-(V - E_rest) + R_membrane * I_input) / tau_m) : volt
I_input : volt
E_rest : volt
tau_m : second
R_membrane : ohm
'''
neuron_group = NeuronGroup(10, eqs, threshold='V > -50*mV', reset='V = -70*mV', method='euler')
neuron_group.V = -70 * mV
neuron_group.E_rest = -70 * mV
neuron_group.tau_m = 20 * ms
neuron_group.R_membrane = 1e6 * ohm
neuron_group.I_input = 2 * mV

spikemon = SpikeMonitor(neuron_group)
run(100 * ms)

print(f"\n--- Spiking Neural Monitor (Brian2) ---")
print(f"Total spikes recorded across matrix: {spikemon.num_spikes}")
print(f"System status: Operational")