import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # backend sans fenêtre graphique
import matplotlib.pyplot as plt
np.random.seed(42)

# Réutilise le même dataset
actions = ["AAPL", "GOOG", "MSFT", "TSLA", "AMZN"]
prix_initiaux = [185, 140, 320, 250, 178]
dates = pd.date_range("2023-01-01", periods=252, freq="B")

data = {}
for action, p0 in zip(actions, prix_initiaux):
    r = np.random.normal(0.0003, 0.015, 252)
    data[action] = p0 * (1 + r).cumprod()

prix_df = pd.DataFrame(data, index=dates)
rendements = prix_df.pct_change().dropna()

# --- MARKOWITZ ---
n_actions = len(actions)
n_simulations = 5000

resultats = []

for _ in range(n_simulations):
    # Pondérations aléatoires qui somment à 1
    poids = np.random.random(n_actions)
    poids = poids / poids.sum()

    # Rendement du portefeuille
    rend_port = (rendements.mean() * poids).sum() * 252

    # Volatilité du portefeuille (tient compte des corrélations)
    cov_matrix = rendements.cov() * 252
    vol_port = np.sqrt(poids @ cov_matrix @ poids)

    # Sharpe
    sharpe_port = rend_port / vol_port

    resultats.append({
        "rendement": rend_port * 100,
        "volatilite": vol_port * 100,
        "sharpe": sharpe_port,
        "poids": poids
    })

df_resultats = pd.DataFrame(resultats)

# Meilleur portefeuille
best = df_resultats.loc[df_resultats["sharpe"].idxmax()]
print("Meilleur Sharpe :", round(best["sharpe"], 3))
print("\nPondérations optimales :")
for action, poids in zip(actions, best["poids"]):
    print(f"  {action} : {poids*100:.1f}%")

# Visualiser le nuage de portefeuilles simulés
# (volatilité en x, rendement en y, couleur = Sharpe)


print("étape 1")
plt.scatter(
    df_resultats["volatilite"],
    df_resultats["rendement"],
    c=df_resultats["sharpe"],
    cmap="viridis",
    alpha=0.5
)
print("étape 2")
plt.colorbar(label="Sharpe")
plt.xlabel("Volatilité (%)")
plt.ylabel("Rendement (%)")
plt.title("Frontière efficiente — Markowitz")
plt.scatter(best["volatilite"], best["rendement"], c="red", s=100, label="Optimal")
plt.legend()
print("étape 3")
plt.savefig(r"C:\Users\User\Desktop\Info_stages_claude\frontiere_efficiente.png")
print("Graphique sauvegardé !")

from scipy.optimize import minimize

def neg_sharpe(poids):
    poids = np.array(poids)
    rend = (rendements.mean() * poids).sum() * 252
    vol = np.sqrt(poids @ (rendements.cov() * 252) @ poids)
    return -rend / vol  # négatif car on minimise

# Contraintes et bornes
contraintes = {"type": "eq", "fun": lambda w: np.sum(w) - 1}  # somme = 1
bornes = [(0, 1) for _ in actions]                             # poids entre 0 et 1
poids_init = [1/n_actions] * n_actions                         # départ équipondéré

# Optimisation
resultat = minimize(neg_sharpe, poids_init, method="SLSQP",
                    bounds=bornes, constraints=contraintes)

print("Sharpe optimal :", round(-resultat.fun, 3))
print("\nPondérations optimales :")
for action, p in zip(actions, resultat.x):
    print(f"  {action} : {p*100:.1f}%")