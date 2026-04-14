import numpy as np
from scipy.stats import norm

def black_scholes(S, K, T, r, sigma, type="call"):
    """
    S     : prix actuel
    K     : strike
    T     : temps avant expiration (en années)
    r     : taux sans risque (ex: 0.05 = 5%)
    sigma : volatilité annualisée
    """
    d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if type == "call":
        prix = S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    else:  # put
        prix = K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    return round(prix, 2)

# Exemple — AAPL
S = 185      # prix actuel
K = 200      # strike
T = 0.25     # 3 mois = 0.25 ans
r = 0.05     # taux sans risque 5%
sigma = 0.23 # volatilité 23%

call = black_scholes(S, K, T, r, sigma, type="call")
put  = black_scholes(S, K, T, r, sigma, type="put")

print(f"Prix du Call : {call}$")
print(f"Prix du Put  : {put}$")

def greeks(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    delta = norm.cdf(d1)                                      # sensibilité au prix
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))          # sensibilité du delta
    vega  = S * norm.pdf(d1) * np.sqrt(T) / 100              # sensibilité à la vol
    theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
             - r * K * np.exp(-r*T) * norm.cdf(d2)) / 365   # valeur temps perdue/jour

    return {"delta": round(delta,4), "gamma": round(gamma,4),
            "vega": round(vega,4), "theta": round(theta,4)}

print("\nGreeks :", greeks(S, K, T, r, sigma))