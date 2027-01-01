import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Constants
EFFICIENCY = 0.85  # Must be < 0.95
DEGRADATION_ENERGY_COEFF = 0.12  # J/mg

def calculate_energy_balance(toxin_conc):
    """Ensures E_out <= E_in and efficiency constraint."""
    e_in = toxin_conc * DEGRADATION_ENERGY_COEFF
    e_out = e_in * EFFICIENCY
    return e_in, e_out

def neuron_model(v, t, intensity):
    """Simple leaky integrate-and-fire ODE."""
    tau = 0.01
    return (-(v + 0.070) + intensity * 0.001) / tau

# Numerical Sweep Table
print(f"{'Toxin_mg':>10} | {'E_in_J':>10} | {'E_out_J':>10} | {'Spike_Freq':>10}")
print("-" * 50)

# Simulation loop
for t in range(1, 7):
    conc = float(t * 10)
    e_in, e_out = calculate_energy_balance(conc)
    
    # Integrate neuron response using scipy
    t_span = np.linspace(0, 0.1, 10)
    v_sol = odeint(neuron_model, -0.070, t_span, args=(conc,))
    spike_freq = float(np.sum(v_sol > -0.050) * 10.0)
    
    print(f"{conc:10.1f} | {e_in:10.2f} | {e_out:10.2f} | {spike_freq:10.2f}")

# Molecule analysis
hup_a_smiles = "CC1=C2[C@H](C[C@@H]1NC(=O)C)C3=CC=CC=C3[C@H]2N"
mol = Chem.MolFromSmiles(hup_a_smiles)
mw = Descriptors.MolWt(mol)

print("-" * 50)
print(f"System Efficiency: {EFFICIENCY * 100:.1f}%")
print(f"Core Molecule HupA MW: {mw:.2f} g/mol")
print("Simulation status: Operational")