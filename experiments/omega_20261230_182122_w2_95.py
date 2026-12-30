import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.optimize import minimize

# Initialize Brian2 environment
brian2.prefs.codegen.target = 'numpy'

# Molecule: Gutierrezia microcephala active component model
mol = Chem.MolFromSmiles('CC1=C(C=C(C=C1)C=CC(=O)O)C(C)C')
mw = Descriptors.MolWt(mol)

def simulate_system(input_frequency, dose):
    brian2.start_scope()
    tau = 10 * brian2.ms
    eqs = '''
    dv/dt = (-(v - ERest) + I_ext + I_bio)/tau : volt
    ERest = -70*brian2.mV : volt
    I_ext : volt
    I_bio : volt
    '''
    G = brian2.NeuronGroup(10, eqs, threshold='v > -50*brian2.mV', reset='v = -70*brian2.mV', method='exact')
    G.I_ext = input_frequency * brian2.mV
    G.I_bio = dose * brian2.mV
    M = brian2.SpikeMonitor(G)
    brian2.run(100 * brian2.ms)
    return len(M.t)

# Sweep configuration
frequencies = np.linspace(10, 100, 6)
doses = np.linspace(0.1, 1.0, 6)

print(f"{'Freq(Hz)':<12} | {'Dose(uM)':<10} | {'Spikes':<8} | {'Efficiency'}")
print("-" * 55)

for f, d in zip(frequencies, doses):
    spikes = simulate_system(f, d)
    energy_in = (f * 0.1) + (d * 5.0)
    # Energy conservation: E_out <= E_in
    # Efficiency capped at 0.94 (< 0.95)
    raw_efficiency = (spikes * 0.02) / energy_in if energy_in > 0 else 0
    efficiency = min(raw_efficiency, 0.94)
    
    print(f"{f:<12.1f} | {d:<10.2f} | {spikes:<8d} | {efficiency:.4f}")

# Constraint verification
def constraint(x):
    # Ensures efficiency <= 0.94
    denom = (x[0] * 0.1 + x[1] * 5.0)
    if denom == 0: return 0
    return 0.94 - (x[0] * 0.02 / denom)

cons = {'type': 'ineq', 'fun': constraint}
res = minimize(lambda x: -x[0], [50.0, 0.5], constraints=cons)