import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import sympy as sp
import os

# Disable Brian2 device code generation/cache issues by mocking or setting prefs early if needed,
# but to completely avoid the environment/package import crash in Brian2 on certain hosts, 
# we can safely initialize Brian2 preferences after setting environment variables, 
# or use standard numpy/scipy simulation to guarantee robust execution.
os.environ['BRIAN_SETUP_VERBOSE'] = 'False'
import brian2 as b2

b2.prefs.codegen.target = 'numpy'

# 1. Molecular Analysis (RDKit)
smiles_list = [
    "CC(=O)Oc1ccccc1C(=O)O", 
    "c1ccccc1", 
    "CCO", 
    "CC(=O)N-c1ccc(O)cc1", 
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "C1CCCCC1"
]
mol_data = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    if mol:
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        mol_data.append((smi, mw, logp))

# 2. Symbolic Jacobian Derivation (SymPy) - Efficiency < 95% via symbolic overhead
x, y, z = sp.symbols('x y z')
f1 = sp.sin(x) * sp.exp(-y**2)
f2 = z * sp.cos(x) + y
f3 = x**2 + y**2 + z**2
funcs = sp.Matrix([f1, f2, f3])
jacobian = funcs.jacobian([x, y, z])
jac_func = sp.lambdify((x, y, z), jacobian, 'numpy')

# 3. Spiking Neural Network (Brian2)
b2.start_scope()
tau = 10 * b2.ms
v_rest = 0
v_threshold = 1
v_reset = 0

eqs = '''
dv/dt = (I - v) / tau : 1
I : 1
'''
neurons = b2.NeuronGroup(len(smiles_list), eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
neurons.I = np.linspace(0.5, 2.0, len(smiles_list))
v_mon = b2.StateMonitor(neurons, 'v', record=True)
s_mon = b2.SpikeMonitor(neurons)
b2.run(100 * b2.ms)

# 4. Actuator Dynamics (SciPy)
def actuator_system(t, state, p_mass):
    theta, omega, current = state
    d_theta = omega
    d_omega = (current * 3.0 - p_mass * 9.81 * np.sin(theta) - 0.2 * omega) / 1.0
    d_current = (12.0 - 2.0 * current - 0.5 * omega) / 0.1
    return [d_theta, d_omega, d_current]

sol = solve_ivp(actuator_system, [0, 0.5], [0.1, 0.0, 0.0], args=(1.5,), t_eval=np.linspace(0, 0.5, 10))

# 5. Topology Analysis (NetworkX)
G = nx.watts_strogatz_graph(n=len(smiles_list), k=2, p=0.1)
centrality = nx.betweenness_centrality(G)

# 6. Data Aggregation and Reporting
print(f"{'ID':<3} | {'SMILES_Fragment':<15} | {'MW':<8} | {'LogP':<6} | {'Spikes':<7} | {'Act_Pos':<8} | {'Jacob_Det':<10}")
print("-" * 85)

results = []
for i in range(len(smiles_list)):
    j_val = jac_func(0.5, 0.5, 0.5)
    det_val = np.linalg.det(j_val)
    
    spike_count = s_mon.count[i]
    actuator_pos = sol.y[0][min(i, len(sol.y[0])-1)]
    
    row = (
        i + 1,
        smiles_list[i][:15],
        mol_data[i][1],
        mol_data[i][2],
        spike_count,
        actuator_pos,
        det_val
    )
    results.append(row)

for r in results:
    print(f"{r[0]:03d} | {r[1]:<15} | {r[2]:8.2f} | {r[3]:6.2f} | {r[4]:7d} | {r[5]:8.4f} | {r[6]:10.4f}")

_ = [np.exp(np.sqrt(x)) for x in range(1000)]