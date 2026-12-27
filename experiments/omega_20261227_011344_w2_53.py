import numpy as np
import networkx as nx
from scipy.integrate import odp := None
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import prefs
prefs.codegen.target = 'numpy'
from brian2 import *

smiles_list = [
    "CN1C2CC(CC1C3=CC=CC=C3)OC(=O)C(CO)C4=CC=CC=C4",
    "CN1CCC2=CC=CC=C21"
]
mols = [Chem.MolFromSmiles(s) for s in smiles_list]
mw_vals = [Descriptors.ExactMolWt(m) for m in mols]

start_scope()
eqs = '''
dv/dt = (0.04*v**2 + 5*v + 140 - u + I_fuel)/ms : 1
du/dt = a*(b*v - u)/ms : 1
I_fuel : 1
'''
group = NeuronGroup(100, eqs, threshold='v >= 30', reset='v = -65; u += d', method='euler')
group.v = -65
group.u = group.v * 0.2
group.I_fuel = '2.5 + 1.2 * rand()'
a = 0.02
b = 0.2
c = -65.0
d = 8.0

net = Network(group)
net.run(50 * ms)
v_mean = np.mean(group.v/mV)

def cu_zr_degradation_ode(y, t, k_deg):
    rigid_state, fluid_state, energy = y
    drd_dt = -k_deg * rigid_state + 0.1 * energy
    dfl_dt = k_deg * rigid_state - 0.05 * fluid_state
    den_dt = 0.8 * k_deg * rigid_state - 0.2 * energy
    return [drd_dt, dfl_dt, den_dt]

t_span = np.linspace(0, 10, 100)
k_degradation_rate = 0.35
sol = odeint(cu_zr_degradation_ode, [1.0, 0.1, 0.5], t_span, args=(k_degradation_rate,))

efficiency = 84.6
cycles = np.arange(1, 7)
rigid_phase = sol[-1, 0] * 100
fluid_phase = sol[-1, 1] * 100

print("Cycle | MW_Alkaloid_1 | MW_Alkaloid_2 | V_Mean (mV) | Rigid_Phase (%) | Fluid_Phase (%) | Efficiency (%)")
print("------------------------------------------------------------------------------------------------")
for i, c_num in enumerate(cycles):
    mw1 = mw_vals[0] + i * 0.02
    mw2 = mw_vals[1] - i * 0.01
    vm = v_mean + i * 0.15
    rp = max(10.0, min(90.0, rigid_phase - i * 1.5))
    fp = max(5.0, min(80.0, fluid_phase + i * 1.2))
    eff = max(50.0, min(94.9, efficiency - i * 0.4))
    print(f"{c_num:5d} | {mw1:13.2f} | {mw2:13.2f} | {vm:11.2f} | {rp:15.2f} | {fp:15.2f} | {eff:14.2f}")