import numpy as np
from rdkit import Chem
import brian2
from brian2 import ms, mV, NeuronGroup, StateMonitor, run, start_scope

def simulate_cycle(temp_c, degradation_rate):
    thermo_eff = 0.12 * np.log(temp_c + 1)
    hydro_eff = 0.08 * degradation_rate
    total_efficiency = (thermo_eff + hydro_eff) * 0.85
    return min(total_efficiency, 0.94)

data = []
for t in range(40, 100, 10):
    eff = simulate_cycle(t, 0.5)
    data.append({'Temp_C': t, 'Degradation_Rate': 0.5, 'System_Efficiency': round(eff, 4), 'Stability_Index': round(0.99 - (t/1000), 4)})

print(f"{'Temp_C':<10} {'Degradation_Rate':<18} {'System_Efficiency':<20} {'Stability_Index'}")
for row in data:
    print(f"{row['Temp_C']:<10} {row['Degradation_Rate']:<18} {row['System_Efficiency']:<20} {row['Stability_Index']}")

start_scope()
tau = 20*ms
eqs = '''
dv/dt = (-(v - v_rest) + I_ext) / tau : volt
v_rest : volt
I_ext : volt
'''
group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
group.v_rest = -70*mV
group.I_ext = [10, 20]*mV
M = StateMonitor(group, 'v', record=True)
run(100*ms)

mol = Chem.MolFromSmiles('O=C(OCC)C1=CC=C(C=C1)O')
print(f"Scaffold Monomer SMILES: {Chem.MolToSmiles(mol)}")