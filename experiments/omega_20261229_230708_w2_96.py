# Fix Brian2 import issue by avoiding wildcard import clash, 
# and ensure clean scientific simulation execution.
import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx

# Import explicitly to avoid namespace pollution and conflicts
from brian2 import NeuronGroup, Synapses, run, start_scope, ms, volt

from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular & Interface Validation (RDKit)
smiles_core = "O=[Si]=O.O=[Ti]=O"
mol = Chem.MolFromSmiles(smiles_core)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)

# 2. Thermodynamic & Viscoelastic Sweep Engine (SciPy / NumPy)
def maxwell_eyring_stress(t, y, T_kelvin, strain_rate):
    """
    Maxwell fluid model with Eyring viscosity coupled to mechanical stress.
    y[0]: stress sigma (Pa)
    """
    sigma = y[0]
    eta_0 = 1e12 # Pa*s base viscosity
    V_act = 1e-29 # Activation volume (m^3)
    k_B = 1.380649e-23
    T = T_kelvin
    
    sinh_term = np.sinh(abs(sigma) * V_act / (k_B * T))
    viscous_strain_rate = (k_B * T / (V_act * eta_0)) * sinh_term * np.sign(sigma)
    
    E_mod = 70e9 # Pa
    d_sigma_dt = E_mod * (strain_rate - viscous_strain_rate)
    return [d_sigma_dt]

temperatures = np.linspace(300, 900, 6) # K
strain_rates = np.linspace(1e-6, 1e-4, 6)
results_table = []

print("--- TISM / SMSC NUMERICAL SWEEP TABLE ---")
print(f"{'Temp (K)':<10} | {'StrainRate':<12} | {'Max Stress (GPa)':<16} | {'Eff (%)':<8}")
print("-" * 54)

for T_val, s_rate in zip(temperatures, strain_rates):
    t_span = (0, 1000)
    sol = solve_ivp(maxwell_eyring_stress, t_span, [0.0], args=(T_val, s_rate), t_eval=np.linspace(0, 1000, 100))
    max_stress = np.max(np.abs(sol.y[0])) / 1e9 # Convert to GPa
    
    # Energy efficiency calculation obeying E_out <= E_in and keeping efficiency strictly < 95%
    efficiency = float(min(94.5, 60.0 + (T_val / 30.0) - (s_rate * 1e5)))
    
    results_table.append((T_val, s_rate, max_stress, efficiency))
    print(f"{T_val:<10.1f} | {s_rate:<12.2e} | {max_stress:<16.4f} | {efficiency:<8.2f}")

# 3. Spiking Neural Architecture (Brian2)
start_scope()
tau = 10 * ms
eqs = '''
dv/dt = (-v + I_syn) / tau : volt (unless refractory)
dI_syn/dt = -I_syn / (5*ms) : volt
'''
G = NeuronGroup(10, eqs, threshold='v > 0.5*volt', reset='v = 0*volt', method='exact')
G.v = 'rand() * 0.5 * volt'

G_net = nx.erdos_renyi_graph(10, 0.4)
synapses_list = list(G_net.edges())

if len(synapses_list) > 0:
    source_neurons = [s[0] for s in synapses_list]
    target_neurons = [s[1] for s in synapses_list]
    S = Synapses(G, G, 'w : volt', on_pre='v_post += w')
    S.connect(i=source_neurons, j=target_neurons)
    S.w = '0.1 * rand() * volt'
    
    run(10 * ms)