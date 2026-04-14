import pandas as pd
import numpy as np

np.random.seed(42)
#modification test de screener.py pour github sur branch sql
#modification test de screener.py pour github
actions = ["AAPL", "GOOG", "MSFT", "TSLA", "AMZN", 
           "JPM", "GS", "BNP", "SG", "AXA"]

prix_initiaux = [185, 140, 320, 250, 178, 150, 380, 60, 25, 30]

dates = pd.date_range("2023-01-01", periods=252, freq="B")

data = {}
for action, p0 in zip(actions, prix_initiaux):
    rendements = np.random.normal(0.0003, 0.015, 252)
    data[action] = p0 * (1 + rendements).cumprod()

prix_df = pd.DataFrame(data, index=dates)

# Rendements journaliers
rendements = prix_df.pct_change().dropna()

# Rendement annualisé par action
rend_annualises = rendements.mean() * 252 * 100

# Volatilité annualisée
vol_annualisees = rendements.std() * np.sqrt(252) * 100

# Sharpe ratio
sharpe = rend_annualises / vol_annualisees


# Résumé propre
screener = pd.DataFrame({
    "rendement_annualise": rend_annualises,
    "volatilite_annualisee": vol_annualisees,
    "sharpe": sharpe
})

print(screener.round(2))
print("\nActions Sharpe > 0.5 :\n", screener[screener["sharpe"] > 0.5])

# Moyennes mobiles — ajoute ça à la suite
ma_20 = prix_df.rolling(window=20).mean()   # MM20 — court terme
ma_50 = prix_df.rolling(window=50).mean()   # MM50 — moyen terme

# Signal simple : prix au-dessus de MM20 = tendance haussière
derniers_prix = prix_df.iloc[-1]            # dernier prix de chaque action
derniere_ma20 = ma_20.iloc[-1]
derniere_ma50 = ma_50.iloc[-1]

screener["signal_ma20"] = (derniers_prix > derniere_ma20)   # True/False
screener["signal_ma50"] = (derniers_prix > derniere_ma50)

print("\nScreener avec signaux :\n", screener.round(2))

# Filtre combiné — Sharpe > 0.5 ET tendance haussière
filtre = screener[(screener["sharpe"] > 0.5) & (screener["signal_ma20"] == True)]
print("\nMeilleures actions :\n", filtre)



# VAR — Value at Risk
# Méthode historique — la plus simple et la plus utilisée

niveau_confiance = 0.05  # 95% de confiance = 5% pire cas

var_historique = rendements.quantile(niveau_confiance)

screener["var_95"] = var_historique  # perte max journalière à 95%

print("\nVaR 95% par action (perte max journalière) :\n", 
      screener["var_95"].round(2))

# Interprétation
for action in actions:
    var = screener.loc[action, "var_95"]
    print(f"{action} : 95% du temps, tu ne perds pas plus de {abs(var):.2f}% par jour")


# VAR MONTE CARLO
n_simulations = 10000

var_mc = {}

for action in actions:
    mu = rendements[action].mean()    # rendement moyen journalier
    sigma = rendements[action].std()  # volatilité journalière
    
    # Simuler 10 000 rendements possibles demain
    simulations = np.random.normal(mu, sigma, n_simulations)
    
    # VaR = 5% pire cas parmi les 10 000 scénarios
    var_mc[action] = np.percentile(simulations, 5)

screener["var_mc"] = pd.Series(var_mc)

print("\nComparaison VaR historique vs Monte Carlo :")
print(screener[["var_95", "var_mc"]].round(3))

