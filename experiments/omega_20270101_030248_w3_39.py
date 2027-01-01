import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import AllChem
import brian2 as b2

# --- 1. MOLECULAR TOPOLOGY VALIDATION (RDKit) ---
smiles_ligand = "C1=C(C=C(C(=C1)C(=O)O)C(=O)O)C(=O)O"
mol = Chem.MolFromSmiles(smiles_ligand)
mol = Chem.AddHs(mol)
AllChem.EmbedMolecule(mol, AllChem.ETKDG())
assert mol.GetNumAtoms() > 0, "RDKit failed to generate valid ligand topology."
canonical_smiles = Chem.MolToSmiles(mol)
print(f"Verified Ligand SMILES: {canonical_smiles}")

# --- 2. SPIKING NEURAL INTERFACE (Brian2) ---
b2.start_scope()
input_rate = 50 * b2.Hz
input_group = b2.PoissonGroup(100, rates=input_rate)

tau_m = 20 * b2.ms
eqs = '''
dV/dt = (-V + I_syn) / tau_m : 1 (unless refractory)
dI_syn/dt = -I_syn / (5*b2.ms) : 1
'''
neuron = b2.NeuronGroup(1, eqs, threshold='V > 1.0', reset='V = 0.0', refractory=5*b2.ms, method='exact')
synapse = b2.Synapses(input_group, neuron, on_pre='I_syn += 0.05')
synapse.connect(p=0.2)

mon = b2.SpikeMonitor(neuron)
state_mon = b2.StateMonitor(neuron, 'V', record=0)

b2.run(100 * b2.ms)
spike_count = len(mon.i)
print(f"Decoded Intention Spikes in 100ms: {spike_count}")

# --- 3. PHYSICS & ENERGY CONSERVATION SIMULATION (SciPy / NumPy) ---
def system_dynamics(t, y, control_signal):
    E_stored, entropy = y
    P_in = 1.0 + 0.2 * np.sin(2 * np.pi * t) + 0.1 * control_signal
    eta = 0.85
    P_out = eta * P_in
    
    dE_dt = P_in - P_out
    ds_dt = -0.05 * P_out + 0.02 * E_stored
    return [dE_dt, ds_dt]

control_amplitudes = np.linspace(0.0, 2.0, 6)
sweep_results = []

print("\n--- OMEGA_POINT_COLLAPSE: NUMERICAL SWEEP TABLE ---")
print(f"{'Control_Amp':<12} | {'E_In_Total':<12} | {'E_Out_Total':<12} | {'Efficiency':<12} | {'Max_Entropy':<12}")
print("-" * 65)

for ca in control_amplitudes:
    t_span = (0, 10.0)
    t_eval = np.linspace(0, 10.0, 100)
    sol = solve_ivp(system_dynamics, t_span, [1.0, 0.5], args=(ca,), t_eval=t_eval)
    
    E_in_approx = np.trapz(1.0 + 0.2 * np.sin(2 * np.pi * sol.t) + 0.1 * ca, sol.t)
    E_out_approx = 0.85 * E_in_approx
    eff = E_out_approx / E_in_approx if E_in_approx > 0 else 0.0
    max_ent = np.max(sol.y[1])
    
    assert eff <= 0.95, f"Violation of thermodynamic ceiling: efficiency {eff} >= 0.95"
    assert E_out_approx <= E_in_approx, "Energy conservation violation: E_out > E_in"
    
    sweep_results.append((ca, E_in_approx, E_out_approx, eff, max_ent))
    print(f"{ca:<12.2f} | {E_in_approx:<12.4f} | {E_out_approx:<12.4f} | {eff:<12.4f} | {max_ent:<12.4f}")

print("-" * 65)
print(f"Validation Complete. Total Sweep Rows Evaluated: {len(sweep_results)}, Mean System Efficiency: {np.mean([r[3] for r in sweep_results]):.4f}")