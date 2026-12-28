import numpy as np
import networkx as nx

# 1. Параметры физической системы (Деградация vs Жесткость)
np.random.seed(42)
time_steps = 100
degradation_rate = 0.03
repair_threshold = 0.7

# 2. Моделирование спа