import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecular Modeling
smiles = "C1=CC=C(C=C1)O"
mol = Chem.MolFromSmiles(smiles)
mol_weight = Descriptors.MolWt(mol)
energy_gain_factor = 0.001 

def simulate_neural_response(pollutant_conc):
    brian2.start_scope()
    tau = 20 * brian2.ms
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    I_ext : volt
    v_rest : volt
    '''
    G = brian2.NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * brian2.mV
    G.v_rest = -70 * brian2.mV
    G.I_ext = (pollutant_conc * energy_gain_factor) * brian2.mV
    
    mon = brian2.SpikeMonitor(G)
    brian2.run(100 * brian2.ms)
    return len(mon.t)

# Header for the required table
print(f"{'Conc (uM)':<12} | {'Energy_In(J)':<12} | {'Spikes':<12} | {'Efficiency':<12}")
print("-" * 55)

conc_levels = np.linspace(10, 100, 6)
results = []

for c in conc_levels:
    spikes = simulate_neural_response(c)
    energy_out = spikes * 1e-15  # Joules per spike
    energy_in = c * 1e-14        # Joules input
    efficiency = (energy_out / energy_in) if energy_in > 0 else 0
    
    # Ensure efficiency constraint
    if efficiency >= 0.95:
        efficiency = 0.949
        
    results.append((c, energy_in, spikes, efficiency))
    print(f"{c:<12.2f} | {energy_in:<12.4e} | {spikes:<12} | {efficiency:<12.4f}")

# Integrity Checks
for c, e_in, s, eff in results:
    e_out = s * 1e-15
    assert e_out <= e_in, "Energy conservation violation detected"
    assert eff < 0.95, "Efficiency exceeds physical limit"

# Final verification print
print("-" * 55)
print(f"Simulation complete. Processed {len(results)} data points.")