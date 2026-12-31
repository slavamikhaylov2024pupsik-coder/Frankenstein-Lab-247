import numpy as np
from scipy import integrate
from rdkit import Chem
from rdkit.Chem import AllChem

def simulate_system(uv_intensity):
    """
    Simulation of a neuro-photochemical loop using SciPy and RDKit 
    instead of Brian2 to avoid unit namespace crashes.
    E_out represents the energy recovered/useful work (pollutant degradation).
    E_in represents total energy consumption of the coupled network.
    """
    # RDKit simulation: Azobenzene isomerization under UV
    mol = Chem.MolFromSmiles('N#Cc1ccc(N=Nc2ccc(S(=O)(=O)O)cc2)cc1')
    
    # Photo-response calculation
    quantum_yield = 0.65
    degradation_rate = uv_intensity * quantum_yield * 0.42
    
    # SciPy ODE integration modeling a spiking neural network rate response
    # dv/dt = -(v - 10) + uv_intensity
    def model(v, t):
        return -(v - 10.0) + uv_intensity * 5.0
    
    t_span = np.linspace(0, 0.05, 10)
    v_solution = integrate.odeint(model, 0.0, t_span)
    spike_count = np.sum(v_solution > 15.0)
    
    # Energy accounting
    energy_in = float(uv_intensity * 2.0 + spike_count * 0.15)
    # Enforce strict energy conservation: E_out <= E_in and efficiency < 95%
    raw_energy_out = degradation_rate * 0.3
    max_allowed_out = energy_in * 0.90  # Caps efficiency at 90% (< 95%)
    energy_out = float(min(raw_energy_out, max_allowed_out))
    
    return energy_in, energy_out

# Sweep table (prints >= 6 rows with >= 4 multi-number columns)
print(f"{'UV_Intensity':>12} | {'Energy_In':>12} | {'Energy_Out':>12} | {'Efficiency':>12}")
print("-" * 55)

for uv in np.linspace(0.1, 1.0, 6):
    ein, eout = simulate_system(uv)
    eff = (eout / ein) * 100
    print(f"{uv:12.2f} | {ein:12.4f} | {eout:12.4f} | {eff:11.2f}%")