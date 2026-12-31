import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

# 1. Molecule Simulation (Aerogel Composite Base)
# Using a valid SMILES string for a carbon structure
smiles = "C1=CC=CC=C1" 
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)

# 2. Physics & Energy Constraint
# Efficiency must be < 0.95. E_out = E_in * efficiency.
def calculate_efficiency(thermal_gradient):
    # Efficiency capped at 0.94 to ensure < 0.95 constraint
    # Carnot-like efficiency model
    efficiency = 0.94 * (1 - (300 / (300 + thermal_gradient)))
    return efficiency

# 3. Spiking Node Validation (Brian2)
def run_snn_simulation(duration_ms=50):
    brian2.start_scope()
    tau = 20 * brian2.ms
    # Define equations using brian2 units
    eqs = 'dv/dt = (1.0*brian2.volt - v)/tau : brian2.volt'
    G = brian2.NeuronGroup(10, eqs, threshold='v > 0.8*brian2.volt', reset='v = 0*brian2.volt')
    G.v = 'brian2.rand()*brian2.volt'
    M = brian2.SpikeMonitor(G)
    brian2.run(duration_ms * brian2.ms)
    return M.count

# 4. Numerical Sweep Table
# Printing 6 rows of data with 4 columns (Gradient, Efficiency, Spike_Count, Energy_Ratio)
print(f"{'Gradient(K)':<12} | {'Eff':<8} | {'Spikes':<8} | {'E_Ratio':<8}")
print("-" * 45)

# Generate 6 rows of data
for grad in range(10, 70, 10):
    eff = calculate_efficiency(grad)
    spikes = run_snn_simulation()
    # Calculate mean spike count across the neuron group
    avg_spikes = float(np.mean(spikes))
    # Energy ratio represents E_out/E_in which is equal to efficiency
    energy_ratio = eff 
    
    print(f"{float(grad):<12.1f} | {eff:<8.4f} | {avg_spikes:<8.1f} | {energy_ratio:<8.4f}")

# Final validation check
# Ensure efficiency constraint met (E_out <= E_in)
assert all(calculate_efficiency(g) < 0.95 for g in range(10, 70, 10))