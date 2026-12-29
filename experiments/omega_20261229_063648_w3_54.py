import numpy as np
from scipy.constants import k as k_B

def simulate_halonb_system():
    # Simulating the interaction between Nb-lattice anharmonicity 
    # and osmotic flux in a bio-synthetic hybrid
    T = np.linspace(300, 400, 5)
    anharmonicity = np.array([0.01, 0.015, 0.02, 0.025, 0.03])
    osmotic_flux = T * k_B * anharmonicity * 1e20
    
    results = np.column_stack((T, anharmonicity, osmotic_flux))
    
    print("Temperature (K) | Anharmonicity | Osmotic Flux")
    print("-" * 45)
    for row in results:
        print(f"{row[0]:15.1f} | {row[1]:13.3f} | {row[2]:12.4e}")

if __name__ == "__main__":
    simulate_halonb_system()