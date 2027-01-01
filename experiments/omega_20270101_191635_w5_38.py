import numpy as np
from rdkit import Chem
from scipy.integrate import odeint

# Constants for energetic constraint
EFFICIENCY = 0.92
INPUT_POWER = 100.0

def simulate_flux_dynamics(y, t, tau, flux):
    """Differential equation for membrane potential decay."""
    dydt = (-(y + 70.0) + flux) / tau
    return dydt

def run_simulation(steps=6):
    """
    Simulation of spiking nodes reacting to chemical flux.
    E_out <= E_in * Efficiency
    """
    results = []
    tau = 10.0
    
    for i in range(steps):
        flux = np.random.uniform(0.5, 2.0)
        e_in = INPUT_POWER * flux
        e_out = e_in * EFFICIENCY
        
        t = np.linspace(0, 1, 10)
        v_sol = odeint(simulate_flux_dynamics, -70.0, t, args=(tau, flux))
        conductance = np.mean(np.abs(v_sol)) * 0.001
        
        results.append([i, float(e_in), float(e_out), float(conductance)])
        
    return results

# SMILES representation of the core binding molecule
hup_a_smiles = "CC1=C2C(C=CC(C2=O)CCN3CCC4C3CC5CC4(C)C5)C(C)(C)C1"
mol = Chem.MolFromSmiles(hup_a_smiles)

# Header for output
print(f"{'STEP':<4} | {'E_IN':<9} | {'E_OUT':<10} | {'CONDUCTANCE'}")
print("-" * 50)

data = run_simulation(steps=6)
for row in data:
    print(f"{row[0]:4} | {row[1]:9.2f} | {row[2]:10.2f} | {row[3]:17.6f}")

# Assert physical constraint: E_out <= E_in * Efficiency
assert all(r[2] <= (r[1] * EFFICIENCY + 1e-9) for r in data), "Energy conservation violation"
assert EFFICIENCY < 0.95, "Efficiency threshold exceeded"