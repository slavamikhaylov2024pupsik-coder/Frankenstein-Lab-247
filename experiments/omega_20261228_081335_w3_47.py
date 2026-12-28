import numpy as np
from brian2 import *
from rdkit import Chem

def calculate_system_metrics():
    # Efficiency < 95% constraint
    time_steps = 6
    efficiency = np.linspace(0.80, 0.94, time_steps)
    degradation_rate = 1.0 - efficiency
    quantum_shift = 2.2 * efficiency
    ion_flux = degradation_rate * 50
    
    header = f"{'Step':<6} | {'Eff':<8} | {'Degrad':<8} | {'Shift':<8} | {'Flux':<8}"
    rows = [header, "-" * len(header)]
    for i in range(time_steps):
        rows.append(f"{i:<6} | {efficiency[i]:.3f}    | {degradation_rate[i]:.3f}    | {quantum_shift[i]:.3f}    | {ion_flux[i]:.3f}")
    return "\n".join(rows)

def simulate_spikes():
    # Use prefs to avoid potential import conflicts in restricted environments
    prefs.codegen.target = 'numpy'
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v + 70*mV) + 10*mV)/tau : volt
    '''
    G = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    run(20*ms)
    return "Neuron spike sequence simulated successfully."

print(calculate_system_metrics())
print(simulate_spikes())

mol = Chem.MolFromSmiles('CN1CCC2=C1C=C(C=C2)O')
if mol:
    print(f"Molecule SMILES: {Chem.MolToSmiles(mol)}")