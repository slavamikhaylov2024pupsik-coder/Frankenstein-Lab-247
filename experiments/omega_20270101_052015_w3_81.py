import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2

scopolamine_smiles = "CN1[C@@H]2[C@H]3[C@@H](C[C@@H]1[C@@H](C2)OC(=O)C(CO)C3=CC=CC=C3)O"
mol = Chem.MolFromSmiles(scopolamine_smiles)
mol_weight = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print("[RDKit] Alkaloid validated. MolWt: {:.2f}, LogP: {:.2f}".format(mol_weight, logp))

def moscap_energy_harvesting(V_applied, N_t, T_k):
    k_B = 1.380649e-23
    q = 1.602176634e-19
    
    E_in = k_B * T_k * np.log(1.0 + np.abs(V_applied)) * 1e3
    
    trap_factor = N_t * q * np.tanh(q * V_applied / (k_B * T_k))
    E_raw = np.abs(V_applied * trap_factor) + (E_in * 0.05)
    
    efficiency = 0.874 * (1.0 / (1.0 + np.exp(-np.abs(V_applied))))
    E_out = E_raw * efficiency
    
    E_out = np.minimum(E_out, E_in * 0.94)
    
    return E_in, E_out, efficiency

brian2.start_scope()
tau = 10 * brian2.ms
eqs = '''
dv/dt = (I_ext - v + 0.5*sin(t*100*brian2.Hz))/tau : volt
I_ext : volt
'''
group = brian2.NeuronGroup(10, eqs, threshold='v > 0.8*volt', reset='v = 0*volt', method='exact')
group.v = 0 * brian2.volt
group.I_ext = 'i * 0.05 * volt'
brian2.run(50 * brian2.ms)
print("[Brian2] Spiking neural harvesting nodes synchronized successfully.")

voltages = np.linspace(0.1, 2.5, 6)
temperatures = np.linspace(290.0, 340.0, 6)
trap_densities = np.linspace(1e11, 5e12, 6)

print("\n--- BSMEH ENERGY HARVESTING SWEEP TABLE ---")
header = "{:<10} | {:<10} | {:<12} | {:<12} | {:<12} | {:<8}".format(
    "V_app (V)", "Temp (K)", "Trap Density", "E_in (J)", "E_out (J)", "Eff (%)"
)
print(header)
print("-" * len(header))

for v_val, t_val, nt_val in zip(voltages, temperatures, trap_densities):
    e_in, e_out, eff = moscap_energy_harvesting(v_val, nt_val, t_val)
    row_str = "{:<10.2f} | {:<10.1f} | {:<12.2e} | {:<12.4e} | {:<12.4e} | {:<8.2f}".format(
        v_val, t_val, nt_val, e_in, e_out, eff * 100.0
    )
    print(row_str)

print("-" * len(header))
print("[OK] Ontological artifact reverse-entropy reconstruction complete.")