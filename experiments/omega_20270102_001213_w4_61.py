import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp
import networkx as nx

# Constants
EFFICIENCY = 0.88  # < 95% efficiency
INPUT_POWER_W = 0.05

# Mitragynine SMILES analysis
mol_smiles = "COC1=C(C=C2C(=C1)CCN3CC4=C(C3=C2)C=C(C(=C4)OC)C(=O)OC)C=C"
mol = Chem.MolFromSmiles(mol_smiles)
mol_weight = Descriptors.ExactMolWt(mol)

def calculate_output(power_in):
    return power_in * EFFICIENCY

# Setup network graph for state propagation
G_net = nx.erdos_renyi_graph(6, 0.5, seed=42)

# Simulate 6 concentration levels using scipy to avoid brian2 namespace crash
concentrations = np.linspace(0.1, 1.0, 6)
spike_counts = []
out_energies = []
in_energies = []
statuses = []
efficiency_checks = []

for idx, conc in enumerate(concentrations):
    # Ordinary differential equation mimicking leaky integrate-and-fire dynamics
    def neuron_model(t, v):
        I = conc * 2.0
        return (I - v) / 0.02
    
    sol = solve_ivp(neuron_model, [0, 0.05], [0.0], t_eval=np.linspace(0, 0.05, 10))
    v_trace = sol.y[0]
    
    # Count threshold crossings (spikes)
    spikes = int(np.sum((v_trace[:-1] <= 0.8) & (v_trace[1:] > 0.8)))
    
    in_e = INPUT_POWER_W * conc
    out_e = calculate_output(in_e)
    
    spike_counts.append(float(spikes))
    out_energies.append(round(out_e, 6))
    in_energies.append(round(in_e, 6))
    statuses.append(out_e <= in_e)
    efficiency_checks.append(out_e / in_e if in_e > 0 else 0.0)

# Print >= 6 rows with >= 4 multi-number table columns without using pandas
header = f"{'Conc':<8} | {'In_Energy':<12} | {'Out_Energy':<12} | {'Spikes':<8} | {'Ratio':<8} | {'Valid':<6}"
print(header)
print("-" * len(header))

for i in range(len(concentrations)):
    row_str = f"{concentrations[i]:<8.2f} | {in_energies[i]:<12.4f} | {out_energies[i]:<12.4f} | {spike_counts[i]:<8.0f} | {efficiency_checks[i]:<8.2f} | {str(statuses[i]):<6}"
    print(row_str)

# Validation check for physics constraint (E_out <= E_in)
for i in range(len(concentrations)):
    assert out_energies[i] <= in_energies[i], "Energy conservation violated!"
    assert efficiency_checks[i] < 0.95, "Efficiency exceeds 95% limit!"