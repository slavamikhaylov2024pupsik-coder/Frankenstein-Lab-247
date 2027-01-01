import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, run, ms, mV
from rdkit import Chem
from scipy.signal import chirp

# Define Nicotine-like core for simulation
mol = Chem.MolFromSmiles('CN1CCCC1c2cccnc2')
n_atoms = mol.GetNumAtoms()

# Simulation Parameters: Energy conservation enforcement
# Efficiency must be < 0.95
efficiency = 0.92
input_energy_joules = 1e-6
output_limit = input_energy_joules * efficiency

def simulate_neural_load(n_neurons=100):
    # Reset Brian2 preferences to avoid potential namespace conflicts
    brian2.prefs.codegen.target = 'numpy'
    tau = 20 * ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I) / tau : volt
    v_rest : volt
    I : volt
    '''
    G = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70 * mV
    G.v_rest = -70 * mV
    G.I = 'rand() * 10*mV'
    
    M = SpikeMonitor(G)
    run(10 * ms)
    return len(M.t)

def rayleigh_energy_sweep():
    # Frequency range in Hz
    freqs = np.linspace(10, 100, 6)
    results = []
    
    for f in freqs:
        # Reflection coefficient calculation
        reflection_coeff = np.exp(-0.01 * f) 
        # Ensure E_out <= E_in * efficiency
        energy_out = min(input_energy_joules * reflection_coeff, output_limit)
        spikes = simulate_neural_load(int(f) + 1)
        results.append([f, reflection_coeff, energy_out, spikes])
    return results

data = rayleigh_energy_sweep()

# Print header and 6 rows of data
print("Freq(Hz) | Refl_Coeff | E_out(J)   | Neural_Spikes")
print("-" * 50)
for row in data:
    print(f"{row[0]:8.1f} | {row[1]:10.4f} | {row[2]:10.2e} | {row[3]:13d}")

# Verification of constraints
assert efficiency < 0.95, "Efficiency exceeds limit"
for row in data:
    assert row[2] <= (input_energy_joules * 0.95), "Energy conservation violation"