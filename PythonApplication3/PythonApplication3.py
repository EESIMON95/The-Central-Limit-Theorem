import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

mu = 100
sigma = 20
n = 25
num_samples = 10000
normal_means = []
for _ in range(num_samples):
    sample = np.random.normal(mu, sigma, n)
    normal_means.append(np.mean(sample))
normal_means = np.array(normal_means)
scale = mu
exp_means = []
for _ in range(num_samples):
    sample = np.random.exponential(scale=scale, size=n)
    exp_means.append(np.mean(sample))
exp_means = np.array(exp_means)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
se_normal = sigma / np.sqrt(n)
axes[0].hist(
    normal_means,
    bins=40,
    density=True,
    alpha=0.7,
    edgecolor='black'
)
x = np.linspace(
    normal_means.min(),
    normal_means.max(),
    500
)
axes[0].plot(
    x,
    norm.pdf(x, mu, se_normal),
    linewidth=2
)
axes[0].set_title("Normal Population")
axes[0].set_xlabel("Sample Mean")
axes[0].set_ylabel("Density")
axes[0].grid(True)
sigma_exp = mu        
se_exp = sigma_exp / np.sqrt(n)
axes[1].hist(
    exp_means,
    bins=40,
    density=True,
    alpha=0.7,
    edgecolor='black'
)
x = np.linspace(
    exp_means.min(),
    exp_means.max(),
    500
)
axes[1].plot(
    x,
    norm.pdf(x, mu, se_exp),
    linewidth=2
)
axes[1].set_title("Exponential Population")
axes[1].set_xlabel("Sample Mean")
axes[1].set_ylabel("Density")
axes[1].grid(True)
plt.suptitle("Central Limit Theorem Demonstration")
plt.tight_layout()
plt.show()
print("NORMAL POPULATION")
print(f"Mean of Sample Means = {np.mean(normal_means):.2f}")
print(f"Std of Sample Means  = {np.std(normal_means):.2f}")
print("\nEXPONENTIAL POPULATION")
print(f"Mean of Sample Means = {np.mean(exp_means):.2f}")
print(f"Std of Sample Means  = {np.std(exp_means):.2f}")
