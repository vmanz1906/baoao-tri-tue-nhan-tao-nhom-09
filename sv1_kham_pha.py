"""SV1 - Khảo sát và khám phá dữ liệu."""
from chung import *

df = load()
print("Số mẫu:", len(df), "| số thuộc tính đầu vào:", len(NUM + CAT))
t = df.groupby("site")["target"].agg(so_mau="size", co_benh="sum")
t["ti_le_benh_%"] = (t.co_benh / t.so_mau * 100).round(1)
print(t.to_string())
print()
print(df[NUM].describe().T[["count", "mean", "std", "min", "max"]].round(1).to_string())

pd.crosstab(df.site, df.target).rename(columns={0: "Không bệnh", 1: "Có bệnh"}).plot(
    kind="bar", stacked=True, figsize=(7, 4), rot=0)
plt.xlabel("Nơi thu thập"); plt.ylabel("Số bệnh nhân"); plt.legend(title="")
save("h_phanbo.png")
plt.figure(figsize=(7, 4))
for v, lb in [(0, "Không bệnh"), (1, "Có bệnh")]:
    plt.hist(df[df.target == v].age, bins=range(25, 81, 5), alpha=0.6, label=lb)
plt.xlabel("Tuổi"); plt.ylabel("Số bệnh nhân"); plt.legend()
save("h_tuoi.png")
(df.groupby("cp").target.mean() * 100).plot(kind="bar", figsize=(7, 4), rot=0)
plt.xlabel("Loại đau ngực (cp)"); plt.ylabel("Tỉ lệ có bệnh (%)")
save("h_cp.png")
