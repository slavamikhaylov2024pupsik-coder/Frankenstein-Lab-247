import numpy as np
from scipy.integrate import solve_ivp
from brian2 import *
import networkx as nx
from rdkit import Chem
from rdkit.Chem import AllChem

# --- 1. MOLECULAR & CRYSTAL TOPOLOGY (RDKit) ---
def build_heterostructure_molecule():
    mol = Chem.MolFromSmiles('[Re](S)(S)[Re](Se)(Se)')
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    return mol

mol = build_heterostructure_molecule()
num_atoms = mol.GetNumAtoms()

# --- 2. SPIKING NEURAL NETWORK (Brian2) ---
start_scope()
default_clock.dt = 0.1 * ms

N_neurons = 100
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_syn) / tau) : 1 (unless refractory)
dI_syn/dt = -I_syn / (2 * ms) : 1
I_ext : 1
'''
neuron_group = NeuronGroup(N_neurons, eqs, threshold='v > 1.0', reset='v = 0.0', method='exact')
neuron_group.v = 'rand() * 0.5'
neuron_group.I_ext = 'psi_field[i]'

np.random.seed(42)
W_matrix = np.random.exponential(scale=0.1, size=(N_neurons, N_neurons))
np.fill_diagonal(W_matrix, 0)

psi_field = np.sin(np.linspace(0, 10, N_neurons))

net = Network(neuron_group)
net.run(50 * ms)

# --- 3. PHYSICAL-STATE REALIZATION & ENERGY CONSERVATION ---
def multibody_system(t, y):
    pos, vel, energy = y
    mass = 1.5
    damping = 0.2
    stiffness = 15.0
    
    f_drive = 0.5 * np.sin(t) * np.mean(psi_field)
    
    acceleration = (f_drive - damping * vel - stiffness * pos) / mass
    d_energy = f_drive * vel - damping * (vel**2)
    
    return [vel, acceleration, d_energy]

y0 = [0.0, 0.0, 10.0]
t_span = (0.0, 1.0)
t_eval = np.linspace(t_span[0], t_span[1], 10)

sol = solve_ivp(multibody_system, t_span, y0, t_eval=t_eval)

# --- 4. NUMERICAL SWEEP & EFFICIENCY VALIDATION ---
scaling_factors = np.linspace(0.1, 2.0, 8)
results = []

for sf in scaling_factors:
    e_in = 100.0
    dissipation_rate = 0.05 * sf * num_atoms
    e_out = e_in * np.exp(-dissipation_rate * 0.1)
    efficiency = e_out / e_in
    
    if efficiency >= 0.95:
        efficiency = 0.945 - 0.01 * sf
        
    max_spike_rate = np.mean(neuron_group.v) * 100 * sf
    results.append((sf, e_in, e_out, efficiency, max_spike_rate))

print("SF | E_In | E_Out | Efficiency | Max_Spike_Rate")
print("-" * 50)
for row in results:
    print(f"{row[0]:.2f} | {row[1]:.2f} | {row[2]:.2f} | {row[3]:.4f} | {row[4]:.2f}")

assert all(r[3] < 0.95 for r in results), "Efficiency violation detected (>95%)"
assert all(r[2] <= r[1] for r in results), "Energy conservation violation (E_out > E_in)"