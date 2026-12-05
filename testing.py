import numpy as np
from scipy.stats import ttest_rel

# 0,+1 rewards
baseline = np.array([153.37, 76.18, 80.53, 86.33])
optimized = np.array([149.08, 66.37, 43.85, 41.62])
t_stat, p_value = ttest_rel(baseline, optimized, alternative="greater")
print("Paired t-test for 0,1 rewards:")
print("t-statistic:", t_stat)
print("p-value:", p_value)

# -1, 0 rewards
baseline = np.array([161.77,79.16,79.94,94.00])
optimized = np.array([154.90,71.12,49.81,49.81])
t_stat, p_value = ttest_rel(baseline, optimized, alternative="greater")
print("Paired t-test for -1,0 rewards:")
print("t-statistic:", t_stat)
print("p-value:", p_value)