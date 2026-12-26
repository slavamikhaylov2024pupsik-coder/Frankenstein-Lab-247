import numpy as np

def simulate_degradation():
    # Efficiency factors based on physics constraints (non-ideal)
    # Energy conversion efficiency < 95%
    solar_intensity = 800  # W/m2
    conversion_efficiency = 0.88 
    
    # PFAS degradation rate constant (k)
    k_rate = 0.045 # 1/hour
    
    # Concrete surface area (m2)
    area = 10.0
    
    # PFAS concentration (mg/L)
    pfas_conc = 50.0 
    
    # Simulation for 24 hours
    time_steps = 24
    results = []
    
    for t in range(time_steps):
        # Energy harvested
        energy_harvested = solar_intensity * conversion_efficiency * area * 0.1
        # Degradation proportional to energy and existing concentration
        decay = pfas_conc * (1 - np.exp(-k_rate * (energy_harvested / 1000)))
        pfas_conc -= decay
        results.append(pfas_conc)
        
    print("Time(h) | PFAS_Conc(mg/L)")
    for i, res in enumerate(results):
        if i % 4 == 0:
            print(f"{i:02d}      | {res:.4f}")

simulate_degradation()