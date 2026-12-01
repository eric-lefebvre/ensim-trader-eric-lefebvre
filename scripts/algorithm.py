"""
Décision automatique pour l'ENSIM Trade Center (même algorithme que le dashboard docs/index.html).

1. Modèle : pour chaque produit, prix(t) = (niveau + dérive·t) × (1 + k·sin(2πt/P + φ)), plancher 0,01
   (forme utilisée par scripts/market_tick.py de l'organisateur ; paramètres estimés sur l'historique).
2. Règle : trois lignes qui suivent la tendance (moyenne, ligne des creux, ligne des sommets).
   Achat de 100 u si le cours passe sous « ligne des creux + s_achat × chemin vers la moyenne »,
   vente de 100 u s'il passe au-dessus de « ligne des sommets − s_vente × chemin vers la moyenne ».
   Un seul argent partagé, ordre du marché A puis B puis C, achats limités par l'argent restant
   moins la réserve de 50 (MIN_MONEY_RESERVE). Le signal passe ensuite dans apply_budget_guard (manuel).
3. Seuils : recherchés par blocs de L ticks (multiple commun des périodes, ex. 96), sur N_BLOCKS blocs,
   pour maximiser la valeur finale prévue. La décision du prochain tick utilise les seuils du bloc 1.

Écrit decision.json (lu par le marché) et docs/data/strategy.json (lu par le dashboard).
Ne fait rien si le marché n'a pas avancé depuis le dernier calcul (sauf FORCE=1).
"""
import json, math, os, subprocess, time
from datetime import datetime, timezone
import numpy as np
import requests

ORGANIZER = "exofri/ensim-trade-center"
TRADER = "eric-lefebvre"
MARKET_PATH = "docs/data/market.json"
HOLDINGS_PATH = f"traders/{TRADER}/holdings.json"
MARKET_URL = f"https://raw.githubusercontent.com/{ORGANIZER}/refs/heads/main/{MARKET_PATH}"
HOLDINGS_URL = f"https://raw.githubusercontent.com/{ORGANIZER}/refs/heads/main/{HOLDINGS_PATH}"
STRATEGY_FILE = "docs/data/strategy.json"
LOG_FILE = "docs/data/decision_log.json"
N_BLOCKS = 3          # horizon de recherche = 3 tranches (288 ticks avec des tranches de 96)
LOT = 100             # unités max par tick et par produit (règle du marché)
GRID = np.round(np.arange(21) * 0.05, 2)          # seuils 0 %, 5 %, ..., 100 %
GRID_B = np.repeat(GRID, 21)                       # 441 paires (achat, vente), même ordre que le dashboard
GRID_S = np.tile(GRID, 21)


# ---------------------------------------------------------------- données
MIN_MONEY_RESERVE = 50 # never let a buy signal spend below this much money

# Règle d'allocation : A et B doivent chacun représenter entre 15 % et 80 % du portefeuille total
# (argent + stocks × prix). Un achat est réduit s'il ferait dépasser 80 %, une vente s'il ferait passer sous 15 %
# (sauf en cas d'alerte de baisse sur le produit : on peut alors descendre sous 15 %).
# Aucune règle pour C.
ALLOC = {"A": (0.15, 0.80), "B": (0.15, 0.80)}

# Seuils optimisés équilibrés : pour B, seuil d'achat et seuil de vente à 10 % près au plus.
BALANCED = {"B": 0.10}

# Règle « pas de risque pour un gain nul » : un achat n'est autorisé que si le gain espéré d'un lot de 100 u
# (achat maintenant, revente au prochain seuil de vente prévu, dans la période qui suit) vaut au moins 10.
# Ex. C qui tend vers 0 : plus acheté sous un cours d'environ 0,6. Les ventes ne sont jamais limitées par cette règle.
MIN_LOT_GAIN = 10.0

# Règle « cycle complet » (C) : on revend tout le stock à chaque cycle.
# - Phase de revente : dès qu'on a vendu, aucun achat tant que le stock n'est pas retombé à 0.
# - Phase d'achat (stock parti de 0) : on n'achète pas plus que ce que la prochaine zone de vente permet de
#   revendre (nombre de ticks où la prévision dépasse le seuil de vente × 100 u), pour finir chaque cycle à 0.
# Les achats restent soumis à MIN_LOT_GAIN.
CYCLE_OUT = {"C"}
LOCK = "_revente_"   # clé de l'état « phase de revente » dans le dict des stocks (ex. units["_revente_C"])

def resale_phase(log_ticks, p, units_now):
    """Vrai si p est en phase de revente, d'après le log des décisions appliquées : on remonte la dernière série
    d'achats ; si le stock avant cette série n'était pas 0 (ou si le dernier ordre était une vente), on revend."""
    if units_now <= 1e-6:
        return False
    bought = 0.0
    for e in reversed(log_ticks):
        x = float(e["decision"].get(p, 0) or 0)
        if x < 0:
            break
        bought += 100 * x
    return units_now - bought > 1

def only(units, p):
    """Stocks réduits au produit p (avec son état de phase de revente s'il en a un)."""
    return {k: v for k, v in units.items() if k in (p, LOCK + p)}

def grid_mask(p):
    """Paires (achat, vente) autorisées pour p parmi les 441 de la grille (None = toutes)."""
    return (np.abs(GRID_S - GRID_B) <= BALANCED[p] + 1e-9) if p in BALANCED else None

def alloc_caps(p, units_p, price, total):
    """(unités achetables, unités vendables) pour respecter la règle d'allocation de p (inf = pas de limite)."""
    if p not in ALLOC:
        return np.inf, np.inf
    lo, hi = ALLOC[p]
    return np.maximum(0.0, (hi * total - units_p * price) / price), np.maximum(0.0, (units_p * price - lo * total) / price)

# --- fourni par le manuel (TP_2_STUDENT_MANUAL), inchangé ---
def fetch_json(url):
    resp = requests.get(url, proxies={"http": None, "https": None}, timeout=(10, 20))
    resp.raise_for_status()
    return resp.json()

# --- fourni par le manuel (TP_2_STUDENT_MANUAL), inchangé ---
def apply_budget_guard(raw_signal, money, price, reserve=MIN_MONEY_RESERVE):
    # A buy signal (positive) that would spend into the reserve gets scaled down,
    # not silently zeroed out -- you still act on the signal, just smaller. A sell
    # signal is never touched here: selling only ever adds money, never risks it.
    if raw_signal <= 0:
        return raw_signal
    if money <= reserve:
        return 0.0
    max_affordable_units = (money - reserve) / price
    desired_units = 100 * raw_signal
    if desired_units <= max_affordable_units:
        return raw_signal
    return round(max_affordable_units / 100, 3)

def fetch_api_json(url, headers):
    resp = requests.get(url, headers=headers, proxies={"http": None, "https": None}, timeout=(10, 20))
    resp.raise_for_status()
    return resp.json()

def fetch_feeds():
    """Lit market.json et holdings.json au même commit (le dernier qui a modifié market.json),
    pour éviter le cache de raw.githubusercontent.com (jusqu'à 5 min de retard)."""
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    try:
        commits = fetch_api_json(f"https://api.github.com/repos/{ORGANIZER}/commits?path={MARKET_PATH}&per_page=1", headers)
        sha = commits[0]["sha"]
        base = f"https://raw.githubusercontent.com/{ORGANIZER}/{sha}"
        return fetch_json(f"{base}/{MARKET_PATH}"), fetch_json(f"{base}/{HOLDINGS_PATH}"), sha
    except Exception as e:
        print(f"API GitHub indisponible ({e}) -- lecture directe des URL raw")
        return fetch_json(MARKET_URL), fetch_json(HOLDINGS_URL), None


# ---------------------------------------------------------------- modèle
HALF_LIFE = 72    # poids d'un tick divisé par 2 tous les 72 ticks (≈ 20 jours) : les événements
                  # récents comptent plus, mais la prévision reste la courbe du modèle (elle ne part pas du dernier point)
# Alerte : moyenne des écarts au modèle sur TOUT l'historique, chaque tick pesant deux fois moins tous les
# ALERT_HALF_LIFE ticks dans le passé (les événements récents comptent beaucoup plus), en « bruits habituels ».
# Seuil calibré sur l'historique (calibrate_alert dans les commentaires du commit) : le pire tick passé est à 0,8.
ALERT_HALF_LIFE = 8      # ≈ 2,2 jours
SHIFT_FACTOR = 1.5       # la prévision suit 1,5 × l'écart moyen récent au modèle
ALERT_THRESHOLD = 0.68   # en bruits habituels : |score| >= 0,68 déclenche (calibré : pire tick passé à 0,80 au plus)
# Ajustement progressif (même règle pour A, B et C), selon la dérive g = score d'alerte / seuil :
#   g = 0 : rien ; |g| <= 0,8 = plage déjà vue sur l'historique -> effet doux ; |g| >= 1 = alerte.
# Voir adjust() plus bas.

class Model:
    def __init__(self, y, half_life=HALF_LIFE):
        y = np.asarray(y, dtype=float)
        n = len(y)
        t = np.arange(n, dtype=float)
        # poids : les ticks récents comptent plus (None = tous les ticks pareils)
        wt = np.ones(n) if half_life is None else 0.5 ** ((n - 1 - t) / half_life)
        # 1) période : balayage de P (pas 0,25), modèle a + b t + c sin + d cos (moindres carrés pondérés)
        best = None
        max_p = min(300, n * 0.9)
        k = 0
        while 6 + 0.25 * k <= max_p:
            P = 6 + 0.25 * k
            w = 2 * math.pi / P
            X = np.column_stack([np.ones(n), t, np.sin(w * t), np.cos(w * t)])
            c = np.linalg.solve(X.T @ (X * wt[:, None]), X.T @ (wt * y))
            sse = float((wt * (X @ c - y) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, P, w, c)
            k += 1
        _, P, w, c = best
        a, b = c[0], c[1]
        si, co = np.sin(w * t), np.cos(w * t)
        ks = kc = 0.0
        # 2) moindres carrés alternés (pondérés) : oscillation relative, puis niveau et dérive
        for _ in range(30):
            r = y / (a + b * t) - 1
            ks, kc = np.linalg.solve([[wt @ (si * si), wt @ (si * co)], [wt @ (si * co), wt @ (co * co)]],
                                     [wt @ (r * si), wt @ (r * co)])
            g = 1 + ks * si + kc * co
            a, b = np.linalg.solve([[wt @ (g * g), wt @ (t * g * g)], [wt @ (t * g * g), wt @ (t * t * g * g)]],
                                   [wt @ (y * g), wt @ (y * t * g)])
        self.a, self.b, self.P, self.w = float(a), float(b), float(P), float(w)
        self.k, self.phi = float(math.hypot(ks, kc)), float(math.atan2(kc, ks))
        # Alerte : bruit habituel (écart relatif prix / modèle, mesure robuste MAD sur tout l'historique), puis
        # moyenne pondérée de tous les écarts, les récents pesant beaucoup plus. Le présent pèse sur l'alerte,
        # pas sur les prévisions (le modèle reste ajusté sur tout l'historique, tous les ticks au même poids).
        rel = y / self.f(t) - 1
        self.noise = float(1.4826 * np.median(np.abs(rel - np.median(rel)))) or 1e-9
        wa = 0.5 ** ((n - 1 - t) / ALERT_HALF_LIFE)
        self.alert_score = float((wa * rel).sum() / wa.sum() / self.noise)       # en bruits habituels
        self.alert_level = self.alert_score / ALERT_THRESHOLD                     # distance au déclenchement (±1)

        # Dérive (±1 = alerte). La prévision est décalée de 1,5 × l'écart moyen récent au modèle (moyenne pondérée,
        # demi-vie 8 ticks) : c'est ce qui a le mieux prévu le prochain tick sur l'historique (B : erreur 1,22 % -> 1,14 %,
        # biais des 20 derniers ticks -1,04 % -> -0,57 %). Un point isolé pèse peu dans cette moyenne.
        self.g = self.alert_level
        self.shift = float(SHIFT_FACTOR * self.alert_score * self.noise)

    def fa(self, t):
        """Prévision utilisée pour décider : la courbe du modèle, décalée d'une part de la dérive récente."""
        return np.maximum(self.f(t) * (1 + self.shift), 0.01)

    def trend(self, t):
        return np.maximum(self.a + self.b * np.asarray(t, dtype=float), 0)

    def f(self, t):
        t = np.asarray(t, dtype=float)
        return np.maximum((self.a + self.b * t) * (1 + self.k * np.sin(self.w * t + self.phi)), 0.01)


BLOCK_TICKS = 96   # longueur fixe d'une tranche (1 cycle de B, 2 de A, 4 de C) : jamais plus de 96 ticks

def block_length(models):
    """Tranche fixée à 96 ticks. On signale seulement si les périodes estimées ne s'y emboîtent plus."""
    for p, m in models.items():
        n = max(1, round(BLOCK_TICKS / m.P))
        if abs(BLOCK_TICKS - n * m.P) > 0.03 * BLOCK_TICKS:
            print(f"Attention : période de {p} estimée à {m.P:.2f}, ne tient pas un nombre entier de fois dans {BLOCK_TICKS} ticks")
    return BLOCK_TICKS


# ---------------------------------------------------------------- simulation vectorisée
def sell_window(m, t, s):
    """Prochaine zone de vente après le tick t avec le seuil de vente s : (cours prévu au 1er tick de la zone,
    nombre de ticks consécutifs de la zone). La zone doit commencer dans la période qui suit ; sinon (0, 0)."""
    W = int(math.ceil(m.P))
    tt = t + np.arange(1, 2 * W + 1)
    tr, pr = m.trend(tt), m.fa(tt)
    hit = (tr > 0) & (pr >= tr * (1 + m.k) - s * tr * m.k)
    if not hit[:W].any():
        return 0.0, 0
    j = int(np.argmax(hit))
    n = int(np.argmax(~hit[j:])) if (~hit[j:]).any() else len(hit) - j
    return float(pr[j]), n

def precompute(models, ps, t0, T):
    i = np.arange(T + 1, dtype=float)
    pre = {}
    for p in ps:
        m = models[p]
        tr = m.trend(t0 + i)
        # prochaine zone de vente pour chaque tick et chaque seuil de vente de la grille (21 valeurs), comme
        # sell_window : cours de revente (sale) et nombre de ticks vendables (nsell), tableaux (T+1, 21)
        W = int(math.ceil(m.P))
        tt = t0 + i[:, None] + np.arange(1, 2 * W + 1)[None, :]
        wtr, wpr = m.trend(tt), m.fa(tt)
        hit = (wtr > 0)[..., None] & (wpr[..., None] >= (wtr * (1 + m.k))[..., None] - GRID[None, None, :] * (wtr * m.k)[..., None])
        first = np.argmax(hit, axis=1)                                   # (T+1, 21)
        found = hit[:, :W, :].any(axis=1)
        sale = np.where(found, np.take_along_axis(wpr, first, axis=1), 0.0)
        idx = np.arange(2 * W)[None, :, None]
        gap = (idx >= first[:, None, :]) & ~hit                           # ticks hors zone après le début de la zone
        end = np.where(gap.any(axis=1), np.argmax(gap, axis=1), 2 * W)
        nsell = np.where(found, end - first, 0)
        pre[p] = {"pr": m.fa(t0 + i), "tr": tr, "low": tr * (1 - m.k), "high": tr * (1 + m.k), "sale": sale, "nsell": nsell}
    return pre

def simulate(ps, plan, L, pre, i0, money, units, T, vary=None):
    """Simule les ticks i0+1 .. T. plan = liste de {p: (b, s)} par bloc de L ticks.
    vary = (bloc, produit) : ce couple prend les 441 paires de GRID_B / GRID_S en parallèle
    (bloc None = tous les blocs). Renvoie (valeur finale, argent, stocks) en tableaux."""
    size = len(GRID_B) if vary else 1
    money = np.full(size, money, dtype=float) if np.isscalar(money) else money.copy()
    lock = {p: (np.full(size, bool(units.get(LOCK + p, False))) if np.isscalar(units.get(LOCK + p, False)) else units[LOCK + p].copy())
            for p in ps if p in CYCLE_OUT}
    units = {p: (np.full(size, units[p], dtype=float) if np.isscalar(units[p]) else units[p].copy()) for p in ps}
    val = np.zeros(size)
    for i in range(i0 + 1, T + 1):
        blk = min(len(plan) - 1, (i - 1) // L)
        val = np.zeros(size)
        for p in ps:
            d = pre[p]
            pr, tr, low, high = d["pr"][i], d["tr"][i], d["low"][i], d["high"][i]
            if vary and vary[1] == p and (vary[0] is None or vary[0] == blk):
                b, s = GRID_B, GRID_S
            else:
                b, s = plan[blk][p]
            if tr > 0:
                zone_b = pr <= low + b * (tr - low)
                k = np.rint(np.asarray(s) / 0.05).astype(int)
                buy = zone_b & ((d["sale"][i][k] - pr) * LOT >= MIN_LOT_GAIN)    # règle du gain minimum
                if p in lock:
                    buy = buy & ~lock[p]                                          # phase de revente : pas d'achat
                sell = ~zone_b & (pr >= high - s * (high - tr))
                total = money + sum(units[q] * pre[q]["pr"][i] for q in ps)    # portefeuille total à ce tick
                cap_b, cap_s = alloc_caps(p, units[p], pr, total)
                qb = np.where(buy, np.minimum(np.minimum(LOT, cap_b), np.maximum(0.0, (money - MIN_MONEY_RESERVE) / pr)), 0.0)
                qs = np.where(sell, np.minimum(np.minimum(LOT, units[p]), cap_s), 0.0)
                if p in lock:   # pas plus que ce que la prochaine zone de vente permet de revendre
                    qb = np.minimum(qb, np.maximum(0.0, d["nsell"][i][k] * LOT - units[p]))
                money = money - qb * pr + qs * pr
                units[p] = units[p] + qb - qs
                if p in lock:
                    lock[p] = (lock[p] | (qs > 0)) & (units[p] > 1e-6)
            val = val + units[p] * pr
    units.update({LOCK + p: v for p, v in lock.items()})
    return money + val, money, units


def optimize_fixed(ps, pre, money0, units0, T):
    """Mêmes seuils sur toute la durée : chaque produit seul, puis tour à tour avec l'argent partagé."""
    big = T + 1
    th = {}
    for p in ps:
        v, _, _ = simulate([p], [{p: (0.2, 0.2)}], big, pre, 0, money0, only(units0, p), T, vary=(None, p))
        if grid_mask(p) is not None:
            v = np.where(grid_mask(p), v, -np.inf)
        j = int(np.argmax(v))
        th[p] = (float(GRID_B[j]), float(GRID_S[j]))
    best = simulate(ps, [th], big, pre, 0, money0, units0, T)[0][0]
    for _ in range(4):
        improved = False
        for p in ps:
            v, _, _ = simulate(ps, [th], big, pre, 0, money0, units0, T, vary=(None, p))
            if grid_mask(p) is not None:
                v = np.where(grid_mask(p), v, -np.inf)
            j = int(np.argmax(v))
            if v[j] > best + 1e-6:
                best, th[p], improved = float(v[j]), (float(GRID_B[j]), float(GRID_S[j])), True
        if not improved:
            break
    return th, float(best)

MIN_GAIN = 0.0005   # on ne change les seuils d'une tranche que si la valeur finale gagne plus de 0,05 %

def descend(ps, plan, pre, money0, units0, L, dying):
    """Amélioration tranche par tranche, produit par produit (max 3 tours), à partir du plan donné.
    - Stabilité : un changement n'est retenu que s'il améliore la valeur finale de plus de MIN_GAIN.
    - Produit dont la tendance atteint 0 pendant l'horizon (ex. C) : d'une tranche à la suivante, le seuil
      d'achat ne peut que baisser et le seuil de vente que monter (on pousse de plus en plus à la vente)."""
    nb = len(plan)
    T = L * nb
    plan = [dict(b) for b in plan]
    best = simulate(ps, plan, L, pre, 0, money0, units0, T)[0][0]
    for _ in range(3):
        improved = False
        for k in range(nb):
            _, m_k, u_k = simulate(ps, plan, L, pre, 0, money0, units0, k * L)   # état au début de la tranche k
            m_k, u_k = float(m_k[0]), {q: v[0].item() for q, v in u_k.items()}
            for p in ps:
                v, _, _ = simulate(ps, plan, L, pre, k * L, m_k, u_k, T, vary=(k, p))
                if grid_mask(p) is not None:
                    v = np.where(grid_mask(p), v, -np.inf)
                if p in dying:
                    ok = np.ones(len(v), dtype=bool)
                    if k > 0:
                        ok &= (GRID_B <= plan[k - 1][p][0] + 1e-9) & (GRID_S >= plan[k - 1][p][1] - 1e-9)
                    if k < nb - 1:
                        ok &= (GRID_B >= plan[k + 1][p][0] - 1e-9) & (GRID_S <= plan[k + 1][p][1] + 1e-9)
                    v = np.where(ok, v, -np.inf)
                j = int(np.argmax(v))
                if v[j] > best * (1 + MIN_GAIN):
                    best, plan[k][p], improved = float(v[j]), (float(GRID_B[j]), float(GRID_S[j])), True
        if not improved:
            break
    return plan, float(best)

def optimize_blocks(ps, pre, money0, units0, L, nb):
    """Seuils propres à chaque tranche de L ticks. Pour ne pas rester bloqué sur une solution « assez bonne »,
    la recherche part de plusieurs plans et garde le meilleur :
      1) les meilleurs seuils identiques sur tout l'horizon ;
      2) tranche 1 = meilleurs seuils sur 1 seule tranche, tranches suivantes = 1) ;
      3) les meilleurs seuils sur 1 seule tranche, recopiés dans toutes les tranches.
    (pour un produit qui tend vers 0, les départs gardent des seuils identiques dans toutes les tranches)."""
    T = L * nb
    fixed, fixed_value = optimize_fixed(ps, pre, money0, units0, T)
    dying = {p for p in ps if (pre[p]["tr"][1:] <= 0).any()}
    starts = [[dict(fixed) for _ in range(nb)]]
    if nb > 1:
        one, _, _ = optimize_blocks(ps, pre, money0, units0, L, 1)
        first = {p: (fixed[p] if p in dying else one[0][p]) for p in ps}
        starts.append([first] + [dict(fixed) for _ in range(nb - 1)])
        starts.append([dict(first) for _ in range(nb)])
    best_plan, best = None, -np.inf
    for start in starts:
        plan, value = descend(ps, start, pre, money0, units0, L, dying)
        if value > best + 1e-6:
            best_plan, best = plan, value
    return best_plan, float(best), fixed_value


def adjust(g):
    """Ajustement selon la dérive g par rapport à la prévision (±1 = ±100 % = alerte) : chaque tranche de 10 % de dérive
    décale de 1 % le seuil d'achat et le seuil de vente, dans le même sens. Renvoie (multiplicateur des achats,
    décalage du seuil d'achat, décalage du seuil de vente), en fraction (0,01 = 1 %).
    - dérive négative : on achète plus tard (-x) et on vend plus tôt (+x) ; à l'alerte de baisse, achats coupés ;
    - dérive positive : on achète plus tôt (+x) et on vend plus tard (-x) ; au pic (alerte d'information), aucun
      décalage, pour qu'un pic ne déclenche jamais d'achat qui n'était pas prévu."""
    x = 0.10 * min(abs(g), 1.0)
    if g <= -1:
        return 0.0, -x, x
    if g < 0:
        return 1.0, -x, x
    if g < 1:
        return 1.0, x, -x
    return 1.0, 0.0, 0.0


def next_decision(models, ps, plan, last, money, units, blocked=()):
    """Décision du prochain tick (identique au 1er tick de la simulation et au dashboard).
    blocked = produits en alerte de baisse : aucun achat (les ventes restent possibles)."""
    dec, reasons = {}, {}
    units = dict(units)
    prices = {q: float(models[q].fa(last + 1)) for q in ps}     # prix prévus au prochain tick (règle d'allocation)
    for p in ps:
        m = models[p]
        t = last + 1
        pr, tr = float(m.fa(t)), float(m.trend(t))
        low, high = tr * (1 - m.k), tr * (1 + m.k)
        b, s = plan[0][p]
        mult, b_bonus, s_bonus = adjust(m.g)          # ajustement progressif selon la dérive
        b, s = min(1.0, max(0.0, b + b_bonus)), min(1.0, max(0.0, s + s_bonus))
        buy_at, sell_at = low + b * (tr - low), high - s * (high - tr)
        q = 0.0
        cap_b, cap_s = alloc_caps(p, units[p], pr, money + sum(units[x] * prices[x] for x in ps))
        if p in blocked:      # alerte de baisse sur p : on a le droit de descendre sous 15 % du portefeuille
            cap_s = np.inf
        sale, nsell = sell_window(m, t, s)
        lot_gain = (sale - pr) * LOT
        if p in CYCLE_OUT:
            cap_b = min(cap_b, max(0.0, nsell * LOT - units[p]))   # revendable à la prochaine zone de vente
        if tr > 0 and pr <= buy_at and p in blocked:
            reasons[p] = f"cours prévu {pr:.3f} <= seuil d'achat {buy_at:.3f}, mais alerte de baisse : achats coupés"
        elif tr > 0 and pr <= buy_at and p in CYCLE_OUT and units.get(LOCK + p):
            reasons[p] = f"cours prévu {pr:.3f} <= seuil d'achat {buy_at:.3f}, mais phase de revente ({units[p]:.0f} u à écouler) : pas d'achat avant d'être à 0"
        elif tr > 0 and pr <= buy_at and lot_gain < MIN_LOT_GAIN:
            reasons[p] = f"cours prévu {pr:.3f} <= seuil d'achat {buy_at:.3f}, mais gain espéré {lot_gain:.1f} par lot < {MIN_LOT_GAIN:g} : pas d'achat"
        elif tr > 0 and pr <= buy_at:
            q = min(LOT * mult, cap_b, max(0.0, (money - MIN_MONEY_RESERVE) / pr))
            money -= q * pr
            units[p] += q
            reasons[p] = f"cours prévu {pr:.3f} <= seuil d'achat {buy_at:.3f}" + (f" (achats x{mult:.2f})" if mult < 1 else "")
        elif tr > 0 and pr >= sell_at:
            q = -min(LOT, units[p], cap_s)
            money -= q * pr
            units[p] += q
            reasons[p] = f"cours prévu {pr:.3f} >= seuil de vente {sell_at:.3f}"
        else:
            reasons[p] = f"cours prévu {pr:.3f} entre {buy_at:.3f} et {sell_at:.3f}"
        dec[p] = math.floor(q + 0.5) / 100     # comme Math.round(q) / 100 dans le dashboard
    return dec, reasons


# ---------------------------------------------------------------- alertes et garde-fou
def detect_alerts(models, history, products):
    """Une alerte par produit quand |score| >= ALERT_THRESHOLD (voir Model) :
    - score négatif : le cours décroche ou s'aplatit sous son modèle -> alerte forte, achats coupés ;
    - score positif : pic, le cours monte bien au-dessus de son modèle -> alerte d'information,
      sans effet sur les ordres (la règle normale continue, aucun achat n'est déclenché par l'alerte)."""
    alerts = {}
    for p in products:
        m = models.get(p)
        if m is None:
            continue
        out = []
        if m.alert_level <= -1:
            what = "s'aplatit ou baisse" if m.b > 0 else "baisse plus vite que prévu"
            out.append({"level": "forte", "kind": "baisse", "block_buy": True,
                        "message": f"{p} décroche sous son modèle : sa tendance {what} (score {m.alert_score:+.2f} bruit, seuil -{ALERT_THRESHOLD:.2f}). "
                                   f"Achats de {p} coupés tant que l'alerte dure ; les ventes restent possibles."})
        elif m.alert_level >= 1:
            out.append({"level": "info", "kind": "pic", "block_buy": False,
                        "message": f"Pic sur {p} : le cours est nettement au-dessus de son modèle (score {m.alert_score:+.2f} bruit, seuil +{ALERT_THRESHOLD:.2f}). "
                                   f"Information seulement : la stratégie continue normalement, aucun achat n'est déclenché par l'alerte."})
        alerts[p] = out
    return alerts


# ---------------------------------------------------------------- signal (contrat du manuel)
_strategy_cache = {}

def build_strategy(history, holdings, products):
    """Modèle + seuils par tranche + signal du prochain tick, calculés une fois pour les 3 produits
    (l'argent est partagé entre eux, donc les signaux se décident ensemble)."""
    ps = [p for p in products if len(history) >= 12]
    models = {p: Model([row[p] for row in history]) for p in ps}
    last = len(history) - 1
    L = block_length(models)
    nb = N_BLOCKS
    money0 = float(holdings["money"])
    units0 = {p: float(holdings["products"][p]) for p in ps}
    log_ticks = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, encoding="utf8") as fh:
            log_ticks = json.load(fh).get("ticks", [])
    for p in CYCLE_OUT & set(ps):
        units0[LOCK + p] = resale_phase(log_ticks, p, units0[p])
    pre = precompute(models, ps, last, L * nb)
    plan, value, fixed_value = optimize_blocks(ps, pre, money0, units0, L, nb)
    alerts = detect_alerts(models, history, ps)
    blocked = {p for p, a in alerts.items() if any(x["block_buy"] for x in a)}
    dec, reasons = next_decision(models, ps, plan, last, money0, units0, blocked)
    return {"alerts": alerts, "models": models, "L": L, "nb": nb, "plan": plan, "value": value,
            "fixed_value": fixed_value, "signals": dec, "reasons": reasons}

def compute_signal(prices, product, history, holdings, products):
    """Signal brut dans [-1, 1] pour un produit (signature étendue comme le permet le manuel :
    historique des 3 produits et holdings, car l'argent est partagé). Passé ensuite dans
    apply_budget_guard par main(), comme dans le squelette du manuel."""
    if len(prices) < 12:
        return 0.0
    if "s" not in _strategy_cache:
        _strategy_cache["s"] = build_strategy(history, holdings, products)
    return max(-1.0, min(1.0, _strategy_cache["s"]["signals"].get(product, 0.0)))


# ---------------------------------------------------------------- log des décisions
def _utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)

def published_decisions():
    """Versions de decision.json publiées, d'après l'historique git : [(heure de publication, sha, décision)].
    Un commit local poussé avec une fusion est daté de la fusion (le marché ne pouvait pas le voir avant)."""
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf8", check=True).stdout
    out = []
    for line in git("log", "--full-history", "--format=%H %cI %P", "--", "decision.json").splitlines():
        sha, date, *parents = line.split()
        if len(parents) <= 1:
            out.append([_utc(date), sha, json.loads(git("show", f"{sha}:decision.json"))])
    for line in git("log", "--merges", "--format=%H %cI %P").splitlines():
        _, date, first, *_ = line.split()
        for c in out:
            if c[1] == first and c[0] < _utc(date):
                c[0] = _utc(date)
    return sorted(out, key=lambda c: c[0])

def update_decision_log(market, new_decision):
    """Ajoute à la fin du log les ticks pas encore notés, avec la décision réellement appliquée par le marché
    (la dernière publiée sur GitHub avant l'heure du tick), puis met à jour la décision en attente.
    Les lignes déjà écrites ne sont jamais modifiées (market.json ne garde que 500 ticks)."""
    log = {"description": ("Décision appliquée par le marché à chaque tick : la dernière version de decision.json publiée "
                           "sur GitHub avant l'heure du tick. Valeurs dans [-1, 1] : +1 = acheter 100 u, -1 = vendre 100 u, 0 = rien."),
           "ticks": []}
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, encoding="utf8") as fh:
            log = json.load(fh)
    try:
        commits = published_decisions()
    except Exception as e:
        print(f"Log non mis à jour (historique git illisible : {e})")
        return
    last_logged = log["ticks"][-1]["tick"] if log["ticks"] else -1
    added = 0
    for row in market["history"]:
        if row["t"] <= last_logged:
            continue
        active = [c for c in commits if c[0] <= _utc(row["timestamp"])]
        if not active:
            continue
        when, sha, dec = active[-1]
        log["ticks"].append({
            "tick": row["t"], "tick_time": row["timestamp"],
            "decision": {p: dec.get(p, 0.0) for p in market["products"]},
            "prices": {p: row[p] for p in market["products"]},
            "decision_published_at": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "decision_commit": sha[:7],
        })
        added += 1
    if new_decision is not None:
        log["pending"] = {"tick": market["history"][-1]["t"] + 1,
                          "decision": {p: new_decision[p] for p in market["products"]},
                          "decision_published_at": new_decision["updated_at"],
                          "decision_commit": "commit de ce run"}
    log["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with open(LOG_FILE, "w", encoding="utf8") as fh:
        json.dump(log, fh, indent=2, ensure_ascii=False)
    print(f"Log des décisions : {added} tick(s) ajouté(s), dernier tick noté {log['ticks'][-1]['tick'] if log['ticks'] else '-'}")


# ---------------------------------------------------------------- main
def main():
    market, holdings, sha = fetch_feeds()
    history = market["history"]
    tick = history[-1]["t"]

    previous = {}
    if os.path.exists(STRATEGY_FILE):
        with open(STRATEGY_FILE) as fh:
            previous = json.load(fh)
    if previous.get("tick") == tick and previous.get("market_generated_at") == market["generated_at"] and os.environ.get("FORCE") != "1":
        print(f"Pas de nouveau tick (dernier : {tick}) -- rien à faire.")
        return

    started = time.time()
    update_decision_log(market, None)   # ticks passés d'abord : la phase de revente de C se lit dans le log
    products = market["products"]
    decision = {}
    for p in products:   # boucle du squelette du manuel : signal puis garde budgétaire
        prices = [row[p] for row in history]
        raw = compute_signal(prices, p, history, holdings, products)
        current_price = prices[-1] if prices else 0
        decision[p] = round(apply_budget_guard(raw, holdings["money"], current_price), 3)
        if not math.isfinite(decision[p]):   # filet de sécurité : jamais de NaN / infini dans decision.json
            print(f"Attention : signal non fini pour {p} -> 0")
            decision[p] = 0.0
    decision["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open("decision.json", "w") as fh:
        json.dump(decision, fh, indent=2)
    update_decision_log(market, decision)

    st = _strategy_cache.get("s")
    if st is None:
        print(f"Historique trop court -- decision.json : {decision}")
        return
    models, L, nb, plan, ps = st["models"], st["L"], st["nb"], st["plan"], list(st["models"])
    value, fixed_value, dec, reasons = st["value"], st["fixed_value"], st["signals"], st["reasons"]

    strategy = {
        "generated_at": decision["updated_at"],
        "tick": tick,
        "market_generated_at": market["generated_at"],
        "market_commit": sha,
        "block_ticks": L,
        "blocks": nb,
        "plan": [{p: {"buy": b[p][0], "sell": b[p][1]} for p in ps} for b in plan],
        "signal_raw": dec,
        "decision": {p: decision[p] for p in products},
        "reasons": reasons,
        "alerts": st["alerts"],
        "expected_value": round(value, 2),
        "expected_value_fixed_thresholds": round(fixed_value, 2),
        "models": {p: {"period": m.P, "level": m.a, "drift": m.b, "amplitude": m.k, "phase": m.phi, "noise": m.noise, "alert_score": m.alert_score, "alert_level": m.alert_level, "g": m.g, "shift": m.shift, "adjust": dict(zip(["buy_mult", "buy_shift", "sell_shift"], adjust(m.g)))} for p, m in models.items()},
        "compute_seconds": round(time.time() - started, 1),
    }
    os.makedirs(os.path.dirname(STRATEGY_FILE), exist_ok=True)
    with open(STRATEGY_FILE, "w") as fh:
        json.dump(strategy, fh, indent=2)

    print(f"Tick {tick} -> decision.json : {decision}")
    for p in ps:
        print(f"  {p}: signal {dec[p]:+.2f} -> après garde {decision[p]:+.3f}  ({reasons[p]})")
    for p, lst in st["alerts"].items():   # visible dans les logs et en annotation dans l'onglet Actions
        for a in lst:
            print(f"::{'error' if a['level'] == 'forte' else 'warning'} title=Alerte {p}::{a['message']}")
    print(f"  seuils bloc 1 : " + ", ".join(f"{p} {plan[0][p][0]:.0%}/{plan[0][p][1]:.0%}" for p in ps))
    print(f"  valeur prévue sur {L * nb} ticks : {value:.0f} (seuils fixes : {fixed_value:.0f}) -- {strategy['compute_seconds']} s")


if __name__ == "__main__":
    main()
