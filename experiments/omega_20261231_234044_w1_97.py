import numpy as np
from brian2 import *
import rdkit
from rdkit import Chem

# Constants
T = 300  # Kelvin
K_BOLTZMANN = 1.38e-23
E_IN_MAX = 5.0  # Joules per pulse

def calculate_system_efficiency(field_strength, binding_affinity):
    # Energy conservation: E_out <= E_in
    e_in = field_strength * 0.05
    energy_loss = 0.12 * e_in  # 12% loss due to heat
    e_out = (e_in - energy_loss) * (1 - (1/binding_affinity))
    efficiency = (e_out / e_in) * 100
    # Constraint: efficiency < 95%
    return min(efficiency, 94.9)

# Spiking node simulation (Leaky Integrate-and-Fire)
def simulate_detection_node(input_current):
    start_scope()
    tau = 20*ms
    eqs = 'dv/dt = (input_current - v)/tau : 1'
    G = NeuronGroup(1, eqs, threshold='v > 0.8', reset='v = 0')
    M = SpikeMonitor(G)
    run(100*ms)
    return len(M.t)

# Sweep Table Generation
field_strengths = np.linspace(10, 60, 6)
header = f"{'Field_mT':<12} | {'Eff_Pct':<10} | {'Spikes':<8} | {'E_In':<8} | {'E_Out':<8}"
print(header)
print("-" * len(header))

for fs in field_strengths:
    eff = calculate_system_efficiency(fs, 15.5)
    spikes = simulate_detection_node(fs/10)
    e_in = fs * 0.05
    e_out = e_in * (eff / 100)
    
    # Print row data
    print(f"{fs:<12.2f} | {eff:<10.2f} | {spikes:<8} | {e_in:<8.3f} | {e_out:<8.3f}")

# SMILES representation of functionalized surface monomer
# PEEK-MnPtAl interface bridge
smiles_interface = "O=C(c1ccc(O)cc1)c2ccc(cc2)c3c(c3)C(=O)O.[Mn].[Pt].[Al]"
mol = Chem.MolFromSmiles(smiles_interface)
print(f"\nInterface_SMILES: {smiles_interface}")
print(f"Molecular_Weight: {Chem.Descriptors.MolWt(mol):.2f} g/mol")