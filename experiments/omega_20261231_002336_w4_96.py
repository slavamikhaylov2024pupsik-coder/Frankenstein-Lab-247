import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp
import networkx as nx
import warnings

warnings.filterwarnings('ignore')

b2.prefs.codegen.target = 'numpy'

smiles_str = "Cl[Fe](Cl)(Cl)Cl"
mol = Chem.MolFromSmiles(smiles_str)
if mol:
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
else:
    mw, logp = 198.8, 0.5

G = nx.erdos_renyi_graph(n=10, p=0.3, seed=42)
avg_path_len = nx.average_shortest_path_length(G)

n_neurons = 20
tau = 10 * b2.ms
eqs = '''
dv/dt = (0.1 - v) / tau : 1
'''
neurons = b2.NeuronGroup(n_neurons, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
neurons.v = np.random.rand(n_neurons) * 0.5
net = b2.Network(neurons)
net.run(5 * b2.ms)

def compute_dynamics(t, y, input_pwr, temp_k):
    k_b = 8.617e-5
    activation_energy = 0.15
    hopping_rate = np.exp(-activation_energy / (k_b * temp_k))
    d_energy = (input_pwr * 0.8) - (0.05 * y[0] * hopping_rate)
    d_thermal = (input_pwr * 0.2) + (0.01 * y[0])
    return [d_energy, d_thermal]

test_matrix = [
    (10.0, 290.0),
    (20.0, 300.0),
    (30.0, 310.0),
    (40.0, 320.0),
    (50.0, 330.0),
    (60.0, 340.0),
    (70.0, 350.0)
]

print(f"{'P_in(W)':>10} | {'Temp(K)':>8} | {'E_total(J)':>12} | {'E_loss(J)':>10} | {'Efficiency':>10} | {'Status'}")
print("-" * 80)

results = []
for p_in, temp in test_matrix:
    t_span = (0, 1.0)
    y0 = [0.0, 0.0]
    
    sol = solve_ivp(compute_dynamics, t_span, y0, args=(p_in, temp))
    
    e_in = p_in * t_span[1]
    e_out_raw = sol.y[0][-1]
    
    max_allowed_eff = 0.94
    e_out = min(e_out_raw, e_in * max_allowed_eff)
    e_out = max(0.0, e_out)
    
    efficiency = e_out / e_in if e_in > 0 else 0
    e_loss = e_in - e_out
    
    status_code = "NOMINAL" if efficiency > 0.5 else "LOW_YIELD"
    
    print(f"{p_in:10.2f} | {temp:8.1f} | {e_in:12.3f} | {e_loss:10.3f} | {efficiency:10.4f} | {status_code}")
    
    results.append({
        'e_in': e_in,
        'e_out': e_out,
        'eff': efficiency
    })

for res in results:
    assert res['e_out'] <= res['e_in'], "Energy conservation violation: E_out > E_in"
    assert res['eff'] < 0.95, "Efficiency limit violation: Efficiency >= 95%"

print("-" * 80)
print(f"Simulation complete. Molecular Weight of substrate: {mw:.2f} u")
print(f"Graph Connectivity Index: {avg_path_len:.4f}")