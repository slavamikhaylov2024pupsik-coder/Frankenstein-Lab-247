import numpy as np

def simulate_metabolic_yield():
    # Efficiency is capped at 95% due to entropy and membrane leakage
    max_efficiency = 0.95
    # Humidity cycles (in percent)
    humidity_levels = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    
    # Activation energy based on Gibbaeum-like osmotic expansion
    activation_threshold = 0.4
    
    # Realistic chemical conversion rate: yield = efficiency * (humidity - threshold)
    yields = np.where(humidity_levels > activation_threshold, 
                      max_efficiency * (humidity_levels - activation_threshold), 
                      0.0)
    
    print(f"Humidity Levels: {humidity_levels}")
    print(f"Chemical Yield Output (mg): {np.round(yields * 100, 2)}")
    print(f"System Efficiency per cycle: {np.mean(yields[yields > 0]) * 100:.2f}%")

if __name__ == "__main__":
    simulate_metabolic_yield()