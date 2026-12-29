import numpy as np

def calculate_junction_efficiency(n_junctions, dissipation_rate):
    base_efficiency = 0.85
    loss = (n_junctions * dissipation_rate) / 10.0
    return base_efficiency - loss

n_data = [1e5, 2e5, 3e5, 4e5, 5e5, 6e5]
results = []

for n in n_data:
    eff = calculate_junction_efficiency(n, 0.000003)
    results.append({
        "Junction_Count": int(n),
        "Efficiency": round(eff, 4),
        "Entropy_Budget": round(1.0 - eff, 4),
        "Stability_Index": round(np.log10(n + 1), 2),
        "State": "ACTIVE" if eff > 0.9 else "CRITICAL"
    })

print(f"{'Junction_Count':<15} {'Efficiency':<12} {'Entropy_Budget':<15} {'Stability_Index':<17} {'State':<10}")
for r in results:
    print(f"{r['Junction_Count']:<15} {r['Efficiency']:<12} {r['Entropy_Budget']:<15} {r['Stability_Index']:<17} {r['State']:<10}")

def verify_stability(tank_level, power_out):
    return "STABLE" if tank_level >= power_out else "UNSTABLE"

print(f"\nVerification Result: {verify_stability(0.55, 0.42)}")