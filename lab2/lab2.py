import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

x1 = np.linspace(1, 40, 700)
x2 = np.linspace(0.1, 10, 700)
y  = 3 * x1 / (1 - np.exp(-x2))

df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
df.to_csv("data.csv", index=False)

# y(x1), x2 = 2
xv = np.linspace(1, 40, 300)
yv = 3 * xv / (1 - np.exp(-2))
plt.figure(1)
plt.scatter(xv, yv)
plt.xlabel("x1")
plt.ylabel("y")
plt.title("y(x1), x2=2")

# y(x2), x1 = 7 ---
xv2 = np.linspace(0.1, 10, 300)
yv2 = 3 * 7 / (1 - np.exp(-xv2))
plt.figure(2)
plt.scatter(xv2, yv2)
plt.xlabel("x2")
plt.ylabel("y")
plt.title("y(x2), x1=7")

#статистика
for c in ["x1", "x2", "y"]:
    print(c, "ср:", round(df[c].mean(), 4),
              "мин:", round(df[c].min(), 4),
              "макс:", round(df[c].max(), 4))
keep = (df.x1 < df.x1.mean()) | (df.x2 < df.x2.mean())
df2 = df[keep]
df2.to_csv("filtered.csv", index=False)
print("осталось строк:", len(df2))

fig = plt.figure(3)
ax = fig.add_subplot(111, projection="3d")
ax.scatter(df.x1, df.x2, df.y, c=df.y, s=10)
ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
plt.show()
