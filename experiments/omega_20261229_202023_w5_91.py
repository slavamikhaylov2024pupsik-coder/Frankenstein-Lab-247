import numpy as np
from scipy.integrate import odeint

def entropy_actuator_dynamics():
    """
    Simulation of a structural system powered by its own degradation.
    Chemical energy from polymer hydrolysis -> Electrical potential -> Structural Rigidity.
    """
    # Constants
    E_BOND = 350000  # J/mol (approx energy in C-O bonds)
    EFFICIENCY_LIMIT = 0.95
    K_DEGRADATION = 0.05  # Rate of degradation
    VOLUME = 0.001  # m^3
    DENSITY = 1200  # kg/m^3
    MOLAR_MASS = 0.114  # kg/mol (PCL monomer)

    def system_equations(y, t):
        # M: mass of polymer (kg), E_stored: harvested energy (J)
        M, E_stored = y
        
        # dM/dt = -k * M (Degradation rate)
        dm_dt = -K_DEGRADATION * M
        
        # dE/dt = (Energy released by degradation * efficiency) - (Energy consumed to maintain rigidity)
        # Power consumed is proportional to the mass to keep it rigid (10W per kg)
        power_harvested = abs(dm_dt / MOLAR_MASS) * E_BOND * 0.15 # 15% harvesting efficiency
        power_consumed = 10.0 * M 
        
        de_dt = power_harvested - power_consumed
        return [dm_dt, de_dt]

    # Initial conditions: 1kg of polymer, 0J stored energy
    y0 = [1.0, 0.0]
    t = np.linspace(0, 50, 10)
    
    sol = odeint(system_equations, y0, t)
    
    # Results formatting
    results = []
    for i in range(len(t)):
        mass = sol[i, 0]
        energy = sol[i, 1]
        # Calculate theoretical efficiency (Power out / Power in)
        p_in = K_DEGRADATION * (mass/MOLAR_MASS) * E_BOND
        p_out = 10.0 * mass
        efficiency = (p_out / p_in) if p_in > 0 else 0
        
        results.append([
            round(t[i], 2), 
            round(mass, 4), 
            round(energy, 2), 
            round(efficiency * 100, 2)
        ])
    
    # Print numerical sweep table
    print(f"{'Time (h)':<10} | {'Mass (kg)':<10} | {'Energy (J)':<12} | {'Efficiency (%)':<15}")
    print("-" * 55)
    for row in results:
        print(f"{row[0]:<10} | {row[1]:<10} | {row[2]:<12} | {row[3]:<15}")

if __name__ == "__main__":
    entropy_actuator_dynamics()

# SMILES Validation (Theoretical):
# PCL: C1CCC(=O)OO1
# Degradation byproduct (6-hydroxyhexanoic acid): C(CCCC(=O)O)CO