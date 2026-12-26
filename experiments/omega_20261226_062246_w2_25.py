import numpy as np

def simulate_degradation_cycle(steps=100):
    time = np.linspace(0, 10, steps)
    w_initial = 1.0
    alpha = 0.15
    beta = 0.12
    
    w = [w_initial]
    efficiency = []
    
    for i in range(1, steps):
        dw = -alpha * w[-1] + beta * (0.8 + 0.2 * np.sin(i))
        new_w = w[-1] + dw
        w.append(new_w)
        eff = 94.0 * (1.0 - abs(dw))
        efficiency.append(max(0, min(93.9, eff)))
        
    return list(zip(range(steps), w, [93.9] + efficiency))

data = simulate_degradation_cycle()

print(f"{'Step':<10} | {'Weight':<15} | {'Efficiency':<10}")
print("-" * 40)
for row in data[::20]:
    print(f"{row[0]:<10} | {row[1]:<15.4f} | {row[2]:<10.2f}")

print("\nSMILES Template:")
print("In1As2In3As1")