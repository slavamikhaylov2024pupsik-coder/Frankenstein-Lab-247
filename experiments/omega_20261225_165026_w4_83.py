import numpy as np

def simulate_regeneration_efficiency(initial_cracks_mm, bacteria_density):
    # Efficiency < 95% due to entropy and limited metabolic rate
    # Physics: Crack filling rate based on metabolic calcification (kg/m3)
    max_efficiency = 0.94
    decay_constant = 0.05
    
    # calcification rate (g/day)
    calc_rate = (bacteria_density * 0.002) * np.exp(-decay_constant * initial_cracks_mm)
    
    energy_input = 1200 # Joules per cycle
    energy_conversion = 0.88 # 88% efficiency
    
    filled_volume = (calc_rate * energy_conversion) / 1000
    
    print(f"Crack Filling Rate: {filled_volume:.4f} cm3/day")
    print(f"Energy Efficiency: {energy_conversion * 100:.1f}%")
    print(f"Healing Potential: {min(max_efficiency, filled_volume * 10):.2f} Pct")

if __name__ == "__main__":
    simulate_regeneration_efficiency(1.5, 500000)