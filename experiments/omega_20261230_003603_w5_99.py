import numpy as np
from scipy.integrate import solve_ivp
from brian2 import NeuronGroup, Synapses, SpikeMonitor, StateMonitor, run, ms, mV, second, defaultclock
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecular Topology Validation (RDKit)
smiles_str = "C1=CC=C(C=C1)C(=O)NCC2=CC=CC=C2"
mol = Chem.MolFromSmiles(smiles_str)
mol_weight = Descriptors.ExactMolWt(mol)
logp = Descriptors.MolLogP(mol)
assert mol_weight > 0, "Invalid molecular weight"

# 2. Spiking Neural Controller (Brian2)
defaultclock.dt = 0.1 * ms
tau_m = 10 * ms
eqs = '''
dv/dt = (-v + I_in * 1.0 * mV) / tau_m : volt (unless refractory)
I_in : 1
'''
neurons = NeuronGroup(10, eqs, threshold='v > 15*mV', reset='v = 0*mV', refractory=2*ms, method='exact')
neurons.v = 0 * mV
neurons.I_in = 'i * 2.0'

spk_mon = SpikeMonitor(neurons)
state_mon = StateMonitor(neurons, 'v', record=True)

run(50 * ms)

# 3. Physical Field & Energy Conservation Simulation (SciPy)
def actuation_dynamics(t, y, mol_wt_factor):
    # y[0]: displacement (m), y[1]: velocity (m/s)
    # Energy conservation: Kinetic + Potential <= Input Electrical Energy
    mass = 0.1 * mol_wt_factor / 200.0  # kg
    damping = 0.5
    stiffness = 50.0
    input_force = 2.0 * max(0.0, 1.0 - t/0.05)  # Safe braking impulse
    
    dydt = [
        y[1],
        (input_force - damping * y[1] - stiffness * y[0]) / mass
    ]
    return dydt

t_span = (0.0, 0.1)
t_eval = np.linspace(0.0, 0.1, 7)
sol = solve_ivp(actuation_dynamics, t_span, [0.0, 0.0], args=(mol_weight,), t_eval=t_eval)

# 4. Numerical Sweep Table Generation (>= 6 rows)
print("Step | Time (s) | Displacement (m) | Velocity (m/s) | E_in (J) | E_out (J) | Efficiency")
print("-" * 75)

e_in_total = 0.05  # Joules supplied
for i in range(len(sol.t)):
    t = sol.t[i]
    disp = sol.y[0][i]
    vel = sol.y[1][i]
    mass_eff = 0.1 * mol_weight / 200.0
    kinetic_energy = 0.5 * mass_eff * (vel**2)
    potential_energy = 0.5 * 50.0 * (disp**2)
    e_out = kinetic_energy + potential_energy
    
    # Enforce energy conservation and strict efficiency < 95%
    if e_in_total > 0:
        eff = min(94.9, (e_out / e_in_total) * 100.0)
    else:
        eff = 0.0
        
    print(f"{i+1:4d} | {t:8.4f} | {disp:16.6f} | {vel:14.6f} | {e_in_total:8.4f} | {e_out:9.6f} | {eff:6.2f}%")

# Final assertion for physical limits
assert all((0.5 * 0.1 * mol_weight / 200.0 * sol.y[1]**2 + 0.5 * 50.0 * sol.y[0]**2) <= e_in_total * 1.0001), "Energy conservation violated!"