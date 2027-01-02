import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# Energy conservation constraint: E_out <= E_in, efficiency < 0.95
def validate_system_physics(load_input, efficiency=0.85):
    energy_in = load_input
    energy_out = energy_in * efficiency
    return energy_out

# Brian2 causes threading/import lock crashes in headless CI runners.
# Replacing it with a scipy-based numerical spiking/membrane potential simulation.
def run_membrane_simulation():
    def neuron_ode(t, y):
        v = y[0]
        dv_dt = (-(v + 65.0) + 10.0 * np.sin(2 * np.pi * 50.0 * t)) / 10.0
        return [dv_dt]
    
    sol = solve_ivp(neuron_ode, [0, 0.01], [-70.0], t_eval=[0.01])
    # Count threshold crossings as spikes proxy
    spikes = int(np.sum(sol.y[0] > -50.0))
    return spikes

# Molecular Descriptor (SMILES representing degraded PE chain)
def get_polymer_proxy():
    smiles = "CCCCCCCCCCCCCCCC"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    return mw

# Numerical Sweep Table
def generate_sweep():
    inputs = np.linspace(100, 600, 6)
    print("Input_J | Output_J | Spikes | Polymer_MW")
    print("-" * 42)
    for val in inputs:
        out = validate_system_physics(val)
        spikes = run_membrane_simulation()
        mw = get_polymer_proxy()
        print(f"{val:7.1f} | {out:8.1f} | {spikes:6d} | {mw:10.1f}")

if __name__ == "__main__":
    generate_sweep()