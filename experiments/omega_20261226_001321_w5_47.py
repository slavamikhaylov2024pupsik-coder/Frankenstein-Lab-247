import numpy as np

def simulate_prosthetic_efficiency(days=30):
    time = np.linspace(0, days, days)
    raw_signal_loss = 0.05 * time + 0.01 * (time ** 1.5)
    
    adaptation_factor = 0.85
    
    mitigated_loss = raw_signal_loss * (1 - adaptation_factor)
    efficiency = 100 - mitigated_loss
    
    print(f"Day | Signal Efficiency (%)")
    print("-" * 25)
    for d in range(0, days, 5):
        print(f"{d:3} | {efficiency[d]:.2f}")

if __name__ == "__main__":
    simulate_prosthetic_efficiency()