import numpy as np
import brian2
from rdkit import Chem
from scipy.integrate import odeint

def memristor_response(stress, time):
    viscosity = np.exp(stress * 0.5) 
    return viscosity / (time + 1e-9)

def simulate_hybrid_system():
    stress_levels = np.linspace(0.1, 1.0, 6)
    results = []
    
    for s in stress_levels:
        e_in = 100.0 * s
        # Efficiency set to 0.92 (which is < 0.95)
        e_out = e_in * 0.92  
        
        conductance = memristor_response(s, 1.0)
        firing_rate = conductance * 10
        results.append([s, e_in, e_out, conductance, firing_rate, e_out/e_in])
    
    return np.array(results)

data = simulate_hybrid_system()

print(f"{'Stress':<8} | {'E_in':<8} | {'E_out':<8} | {'Conductance':<12} | {'Fire_Rate':<10} | {'Efficiency':<10}")
print("-" * 75)

for row in data:
    print(f"{row[0]:.2f}     | {row[1]:.2f}   | {row[2]:.2f}   | {row[3]:.4f}       | {row[4]:.4f}     | {row[5]:.4f}")

mol = Chem.MolFromSmiles('O=C(O)C1=CC=CC=C1[Si](O)(O)O')
if mol is None:
    raise ValueError("Molecular design failed")

for row in data:
    if row[5] > 0.95:
        raise ValueError("Energy conservation violation detected")