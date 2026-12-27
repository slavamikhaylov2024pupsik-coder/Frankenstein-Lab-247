import numpy as np
import scipy.integrate as integrate
import networkx as nx

def simulate_ciem_dynamics():
    time_steps = 100
    t = np.linspace(0, 10, time_steps)
    
    # Paraconsistent State Variables: A (Actuation/Rigidity) & non-A (Degradation/Fluidity)
    degradation_rate = 0.05
    initial_mass = 1.0
    
    mass_array = []
    actuation_force = []
    efficiency_array = []
    current_density = []
    temperature = []
    entropy_gen = []
    
    current_mass = initial_mass
    for step in range(time_steps):
        # Non-A: Degradation fuels the system
        current_mass -= degradation_rate * 0.01
        if current_mass < 0.1:
            current_mass = initial_mass # Homeostatic reset (stable cycle)
            
        # A: Rigid actuation via Laplace force in soft channels
        j = 100.0 * current_mass # Current density proportional to available mass
        b_field = 0.5 # Tesla
        force = j * b_field * np.sin(t[step])
        
        # Efficiency strictly < 95% due to thermodynamic losses
        eff = 85.0 * (current_mass / initial_mass) * 0.95
        
        temp = 298.15 + (j**2) * 1e-4
        entropy = j * 0.01 / temp
        
        mass_array.append(current_mass)
        actuation_force.append(abs(force))
        efficiency_array.append(eff)
        current_density.append(j)
        temperature.append(temp)
        entropy_gen.append(entropy)
        
    print("Step | Mass (g) | Force (N) | Current (A/m^2) | Temp (K) | Entropy | Efficiency (%)")
    print("-" * 75)
    for i in range(0, time_steps, 15):
        print(f"{i:4d} | {mass_array[i]:8.3f} | {actuation_force[i]:9.3f} | {current_density[i]:15.2f} | {temperature[i]:8.2f} | {entropy_gen[i]:7.4f} | {efficiency_array[i]:14.2f}")

if __name__ == "__main__":
    simulate_ciem_dynamics()