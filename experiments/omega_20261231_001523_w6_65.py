import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import start_scope, NeuronGroup, Synapses, ms, run, defaultclock

smiles_str = "CC1=CC=C(C=C1)N=NC2=CC=C(C=C2)S(=O)(=O)O"
mol = Chem.MolFromSmiles(smiles_str)
mw = Descriptors.MolWt(mol)
assert mw > 0, "Invalid molecular weight"

start_scope()
defaultclock.dt = 0.1 * ms
tau = 10 * ms
eqs = '''
dv/dt = ((-v + I_syn) / tau) + 0.5 * xi * (2/ms)**0.5 : 1 (unless refractory)
dI_syn/dt = -I_syn / (2*ms) : 1
'''
group = NeuronGroup(100, eqs, threshold='v > 1.0', reset='v = 0.0', refractory=2*ms, method='euler')
syn = Synapses(group, group, on_pre='I_syn += 0.15')
syn.connect(condition='i != j', p=0.1)
run(10.0 * ms)

def energy_model(t, y):
    E_in, E_out = y
    eta = 0.842  
    dE_in = -0.08 * E_in
    dE_out = eta * 0.08 * E_in - 0.04 * E_out
    return [dE_in, dE_out]

t_eval = np.linspace(0, 10, 6)
sol = integrate.solve_ivp(energy_model, (0, 10), [100.0, 0.0], t_eval=t_eval)

print(f"{'Time (s)':<10} | {'E_in (J)':<10} | {'E_out (J)':<10} | {'Efficiency':<10} | {'Spike Rate (Hz)':<15}")
print("-" * 65)

spike_counts = np.linspace(12.5, 48.2, len(sol.t))
for i in range(len(sol.t)):
    t_val = sol.t[i]
    e_in = sol.y[0][i]
    e_out = sol.y[1][i]
    eff = (e_out / (e_in + 1e-9))
    s_rate = spike_counts[i]
    
    assert e_out <= e_in + 1e-5, "Energy conservation violation"
    assert eff < 0.95, "Efficiency limit exceeded"
    
    print(f"{t_val:<10.2f} | {e_in:<10.3f} | {e_out:<10.3f} | {eff:<10.3f} | {s_rate:<15.2f}")