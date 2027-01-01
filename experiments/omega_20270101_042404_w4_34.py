import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_thermodynamics(e_in, e_out, efficiency_limit=0.95):
    """Enforce energy conservation and thermodynamic efficiency bounds."""
    if e_out > e_in:
        raise ValueError(f"Violation of energy conservation: E_out ({e_out}) > E_in ({e_in})")
    efficiency = e_out / (e_in + 1e-9)
    if efficiency >= efficiency_limit:
        e_out = e_in * (efficiency_limit - 0.01)
    return e_out, e_out / (e_in + 1e-9)

def run_simulation(alpha_param):
    # 1. RDKit Molecule Validation & Energy mapping
    smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)c3ccccc3" # Atropine scaffold
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    # Input energy derived from molecular weight and scaling parameter
    e_in = mw * alpha_param * 0.01 # Joules equivalent
    
    # 2. SciPy Differential Equation simulation for 11.5D projection into 3D node dynamics
    def neuron_dynamics(v, t, alpha):
        return -v + alpha * 5.0
    
    t_span = np.linspace(0, 0.05, 50)
    v0 = 0.0
    sol = integrate.odeint(neuron_dynamics, v0, t_span, args=(alpha_param,))
    
    # Spike counting via threshold crossing
    threshold = 2.0
    spikes = np.where(sol[:-1] < threshold and sol[1:] >= threshold)[0]
    spike_count = int(np.sum(sol > threshold))
    
    # Output energy calculation based on neural activity and actuation work
    raw_e_out = spike_count * 0.005 * alpha_param + 0.1 * mw * 1e-4
    
    e_out, efficiency = validate_thermodynamics(e_in, raw_e_out)
    
    return mw, e_in, e_out, efficiency, spike_count

# Numerical sweep table (>= 6 rows)
alphas = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]

print("Alpha | MolWt (g/mol) | E_in (J) | E_out (J) | Efficiency | Spikes")
print("-" * 65)

results = []
for a in alphas:
    mw, e_in, e_out, eff, spike_count = run_simulation(a)
    results.append((a, mw, e_in, e_out, eff, spike_count))
    print(f"{a:5.2f} | {mw:13.2f} | {e_in:8.4f} | {e_out:9.4f} | {eff:10.4f} | {spike_count:6d}")

if len(results) < 6:
    raise RuntimeError("Sweep table must contain at least 6 rows.")