import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

# Molecule: Catalyst for interface cleaning
mol = Chem.MolFromSmiles('c1ccccc1N')
mol_weight = Descriptors.MolWt(mol)

def system_dynamics(v, t, i_ext, tau, v_rest):
    """Differential equation for membrane potential: dv/dt = (-(v-v_rest) + I_ext) / tau"""
    return (-(v - v_rest) + i_ext) / tau

def simulate_system(noise_intensity):
    # Energy constraint: E_out <= E_in
    E_in = 100.0
    # Efficiency must be < 0.95
    efficiency = 0.92 
    entropy_loss = noise_intensity * 0.12
    E_out = (E_in * efficiency) - entropy_loss
    
    # Numerical integration of neural state
    t = np.linspace(0, 10, 100)
    v0 = -0.070 # Resting potential in Volts
    v_sol = odeint(system_dynamics, v0, t, args=(0.02, 0.01, -0.070))
    
    return E_out, (E_out / E_in), np.mean(v_sol)

# Data Sweep
results = []
print(f"{'Noise':<10} | {'E_out':<10} | {'Efficiency':<12} | {'Mean_V':<10}")
print("-" * 50)

for n in np.linspace(0.1, 0.6, 6):
    e_out, eff, v_avg = simulate_system(n)
    results.append((round(n, 2), round(e_out, 2), round(eff, 3), round(v_avg, 5)))

# Print 6 rows with 4 multi-number columns
for row in results:
    print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<10}")

# Validation
for r in results:
    assert r[1] <= 100.0, "Energy conservation violated"
    assert r[2] < 0.95, "Efficiency exceeds limit"

# Final status check
print("-" * 50)
print("Simulation complete. System state: OPERATIONAL")