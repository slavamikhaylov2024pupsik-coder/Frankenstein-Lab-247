import numpy as np

# Simulation of Memristive Bio-Interface Conductivity
# I = V * G, where G (conductance) is a function of protein state (phi)
# phi follows a logistic growth model constrained by energy conservation

def simulate_bmes(steps=100):
    voltage = np.sin(np.linspace(0, 2 * np.pi, steps))
    conductance = 0.5
    energy_in = 0.0
    energy_out = 0.0
    
    # Constants
    efficiency = 0.88
    alpha = 0.15 # Sensitivity to chemical gradient
    
    results = []
    
    for v in voltage:
        # Update conductance based on local electric field and chemical interaction
        d_conductance = alpha * (v**2) * (1 - conductance)
        conductance += d_conductance
        
        # Power calculation
        p_in = abs(v) * 0.1
        p_out = p_in * efficiency * conductance
        
        energy_in += p_in
        energy_out += p_out
        
        results.append((v, conductance, p_out))
        
    print(f"Total Input Energy: {energy_in:.4f} J")
    print(f"Total Output Energy: {energy_out:.4f} J")
    print(f"System Efficiency: {(energy_out/energy_in)*100:.2f} %")
    print(f"Final State Conductance: {results[-1][1]:.4f} S")

if __name__ == "__main__":
    simulate_bmes()