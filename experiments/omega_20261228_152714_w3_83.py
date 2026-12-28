import numpy as np
from scipy.linalg import solve_continuous_are

def simulate_entropic_drone():
    time_steps = 6
    plastic_energy_density = 46000
    efficiency_biological = 0.12
    
    mass = 5.0
    energy_stored = 100.0
    results = []

    for t in range(time_steps):
        dm = 0.15 * (1 + 0.05 * t)
        energy_gen = dm * plastic_energy_density * efficiency_biological
        
        A = np.array([[0, 1], [0, -0.1 * (5.0/mass)]]) 
        B = np.array([[0], [1/mass]])
        Q = np.eye(2) * 10
        R = np.array([[1]])
        
        try:
            P = solve_continuous_are(A, B, Q, R)
            stability_cost = np.trace(P) * 0.5
        except:
            stability_cost = 50.0

        energy_stored += (energy_gen - stability_cost)
        mass -= dm
        stability_index = 1.0 - (stability_cost / 200.0)
        
        results.append([
            t + 1,
            round(mass, 3),
            round(energy_gen, 2),
            round(max(0, stability_index), 4),
            round(dm, 3),
            round(efficiency_biological * 100, 1)
        ])

    header = f"{'Step':<6} | {'Mass(kg)':<10} | {'Gen(kJ)':<10} | {'Stab':<8} | {'Rate':<8} | {'Eff(%)':<6}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(f"{row[0]:<6} | {row[1]:<10} | {row[2]:<10} | {row[3]:<8} | {row[4]:<8} | {row[5]:<6}")

if __name__ == "__main__":
    simulate_entropic_drone()