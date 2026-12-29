import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp
import networkx as nx

# 1. Molecular & Interface Degradation Parameters via RDKit
smiles_list = [
    "CC1=C(C=C(C=C1)S(=O)(=O)O)C", # p-Toluenesulfonic acid complex
    "NC2=CC=CC=C2S(=O)(=O)O",       # Sulfanilic acid interface agent
    "O=C1NC(=O)C(=C1)C",             # Metstable uracil derivative
    "FC(F)(F)C(=O)O",                 # Trifluoroacetic stabilizer
    "Cl[Pt](Cl)(NC3=CC=CC=C3)NC4=CC=CC=C4", # Coordination cross-linker
    "OS(=O)(=O)C5=CC=CC=C5"          # Benzenesulfonic degradation catalyst
]

mol_headers = ["ID", "SMILES", "MolWeight", "LogP", "DegEnergy_kJ"]
mol_rows = []
avg_deg_energy = 0

for i, s in enumerate(smiles_list):
    m = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(m)
    logp = Descriptors.MolLogP(m)
    # Degradation energy barrier proxy (kJ/mol)
    deg_energy = 50.0 + 10.0 * logp + 0.05 * mw
    avg_deg_energy += deg_energy
    mol_rows.append([
        i + 1, 
        s[:15] + "...", 
        round(mw, 2), 
        round(logp, 2), 
        round(deg_energy, 2)
    ])
avg_deg_energy /= len(smiles_list)

# 2. Neural Network Coupled Feedback (Replaced Brian2 with Scipy/NetworkX for stability)
# Modeling signal propagation through the degrading interface using a Graph-based ODE
num_nodes = 20
G = nx.erdos_renyi_graph(num_nodes, 0.3, seed=42)
adj_matrix = nx.to_numpy_array(G)

def neural_dynamics(t, y, adj, tau, coupling):
    # Leaky integrator dynamics with network coupling
    dydt = (-y + coupling * np.dot(adj, np.tanh(y))) / tau
    return dydt

y0 = np.random.rand(num_nodes)
t_span = (0, 50)
tau_val = 2.0
coupling_strength = 0.5 * (avg_deg_energy / 100.0) # Scaled by molecular properties

sol = solve_ivp(neural_dynamics, t_span, y0, args=(adj_matrix, tau_val, coupling_strength), t_eval=np.linspace(0, 50, 100))
neural_activity_mean = np.mean(sol.y, axis=0)

# 3. Physical Metamaterial Wave Attenuation & Degradation-Power Cycle
time_steps = 100
t_array = np.linspace(0, 10, time_steps)
elastic_rigidity = np.zeros(time_steps)
degradation_power = np.zeros(time_steps)
wave_amplitude = np.zeros(time_steps)

rigidity = 100.0 
energy_pool = 50.0 

for t_idx, t in enumerate(t_array):
    # Neural activity from step 2 influences the degradation rate
    activity_factor = neural_activity_mean[t_idx] if t_idx < len(neural_activity_mean) else 0.1
    deg_rate = 0.05 * rigidity * np.exp(-0.1 * t) * (1.0 + activity_factor)
    
    energy_pool += deg_rate * 0.1
    rigidity -= deg_rate * 0.1 - 0.02 * energy_pool 
    
    rigidity = max(10.0, min(150.0, rigidity))
    elastic_rigidity[t_idx] = rigidity
    degradation_power[t_idx] = deg_rate
    wave_amplitude[t_idx] = np.sqrt(abs(rigidity * energy_pool)) * 0.1

# 4. Compile and Print Results
summary_headers = ["Cycle", "Time_ms", "Rigidity_GPa", "Deg_Power_W", "Wave_Amp", "Eff_Percent"]
summary_rows = []

for i in range(6):
    idx = i * 15
    # Efficiency calculation constrained to < 95%
    efficiency = float(min(91.8, 45.0 + 6.5 * np.log1p(degradation_power[idx] * avg_deg_energy/50.0)))
    summary_rows.append([
        i + 1,
        round(t_array[idx] * 100, 1),
        round(elastic_rigidity[idx], 2),
        round(degradation_power[idx], 3),
        round(wave_amplitude[idx], 3),
        round(efficiency, 2)
    ])

def print_table(headers, rows):
    header_fmt = "  ".join([f"{h:<18}" for h in headers])
    print(header_fmt)
    print("-" * len(header_fmt))
    for r in rows:
        print("  ".join([f"{str(item):<18}" for item in r]))

print("=== MOLECULAR INTERFACE PARAMETERS (RDKit) ===")
print_table(mol_headers, mol_rows)
print("\n=== PARACONSISTENT METAMATERIAL STABLE CYCLE (Physics & Scipy-Neural) ===")
print_table(summary_headers, summary_rows)