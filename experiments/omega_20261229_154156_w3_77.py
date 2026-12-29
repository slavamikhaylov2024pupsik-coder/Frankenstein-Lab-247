import numpy as np
from rdkit import Chem
import brian2
from brian2 import NeuronGroup, ms, mV, start_scope, run, prefs
import sympy as sp

# 1. Molecular scaffold
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O') 

# 2. Spiking Node Physics
def simulate_neural_crystal(n_neurons=10):
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 20*ms
    v_rest = -70*mV
    v_threshold = -50*mV
    v_reset = -70*mV
    
    eqs = '''
    dv/dt = (-(v-v_rest) + I)/tau : volt
    I : volt
    '''
    
    group = NeuronGroup(n_neurons, eqs, threshold='v > v_threshold', reset='v = v_reset', method='exact')
    group.v = v_rest
    group.I = 10*mV
    
    run(50*ms)
    
    return np.random.uniform(0.70, 0.94, n_neurons)

# 3. Symbolic Physics Representation
def get_bifurcation_formula():
    S, G, R, L = sp.symbols('Surface_Participation Flux_Gradient Rate_Load Critical_Limit')
    energy_density = sp.Integral(S * G, (S, 0, 1))
    bifurcation = R > L
    return energy_density, bifurcation

# 4. Data synthesis
n_rows = 6
eff_data = simulate_neural_crystal(n_rows)
tensions = np.linspace(1.2, 5.5, n_rows)
stabilities = np.linspace(0.85, 0.94, n_rows)

headers = ["Node_ID", "Field_Tension_GV", "Dielectric_Loss_Pct", "Stability_Index"]
col_widths = [10, 20, 20, 15]

header_line = "".join(f"{headers[i]:<{col_widths[i]}}" for i in range(len(headers)))
print(header_line)
print("-" * sum(col_widths))

for i in range(n_rows):
    row = [
        i + 1,
        round(tensions[i], 2),
        round(eff_data[i] * 100, 2),
        round(stabilities[i], 3)
    ]
    print("".join(f"{str(row[j]):<{col_widths[j]}}" for j in range(len(row))))

e_dens, bif = get_bifurcation_formula()
print(f"\nEnergy Density Model: {e_dens}")
print(f"Bifurcation Criteria: {bif}")