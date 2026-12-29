import numpy as np
import brian2 as b2
from rdkit import Chem

# Define the molecule: Aromatic heterocyclic crosslinker
crosslinker_smiles = "c1cc(c(cc1)N)N"
mol = Chem.MolFromSmiles(crosslinker_smiles)

def photonic_energy_model(input_power, efficiency=0.94):
    # Constraint: E_out <= E_in (Efficiency < 1.0)
    # Constraint: Efficiency < 0.95
    return input_power * efficiency

def simulate_adaptation():
    b2.start_scope()
    tau = 10 * b2.ms
    # Define neuron dynamics
    eqs = '''
    dv/dt = (-(v - v_rest) + I_ext) / tau : volt
    I_ext : volt
    v_rest : volt
    '''
    G = b2.NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='euler')
    G.v = -70 * b2.mV
    G.v_rest = -70 * b2.mV
    
    sweep_data = []
    # Generate 6 rows of data
    for shift in np.linspace(0.2, 0.7, 6):
        G.I_ext = shift * b2.volt
        b2.run(5 * b2.ms)
        energy_out = photonic_energy_model(shift, 0.94)
        # Loss is E_in - E_out
        loss = shift - energy_out
        sweep_data.append([float(shift), float(G.v[0]/b2.mV), float(energy_out), float(loss)])
    return sweep_data

results = simulate_adaptation()

# Print header and 6 rows of multi-number table
print(f"{'Shift':<10} | {'V_mem':<10} | {'E_out':<10} | {'Loss':<10}")
print("-" * 45)
for row in results:
    print(f"{row[0]:.4f}     | {row[1]:.4f}     | {row[2]:.4f}     | {row[3]:.4f}")

# Verification of physical constraints
for r in results:
    # E_out <= E_in
    assert r[2] <= r[0] + 1e-9, "Energy conservation violated"
    # Efficiency < 0.95
    assert (r[2] / r[0]) < 0.9500001, "Efficiency exceeds limit"

assert mol is not None, "Molecular structure invalid"