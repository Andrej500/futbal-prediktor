import json
import requests
import pandas as pd
import os
from datetime import datetime, timedelta, timezone
from scipy.stats import poisson
from collections import defaultdict

# ---------------------------------------------------------------------------
# Pomocné funkcie
# ---------------------------------------------------------------------------
def get_nhl_season():
    teraz = datetime.now(timezone.utc)
    return teraz.year if teraz.month >= 10 else teraz.year - 1

def fetch_schedule(date_str):
    url = f"https://api-web.nhle.com/v1/schedule/{date_str}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    return resp.json()

def extract_games(data):
    games = []
    if 'gameWeek' in data:
        for day in data['gameWeek']:
            games.extend(day.get('games', []))
    elif 'games' in data:
        games = data['games']
    return games

def extract_score(game):
    home_score = game.get('homeTeam', {}).get('score')
    away_score = game.get('awayTeam', {}).get('score')
    if home_score is None and 'score' in game:
        home_score = game['score'].get('home')
        away_score = game['score'].get('away')
    return home_score, away_score

def parse_start_time(game):
    start_str = game.get('startTimeUTC') or game.get('start_time_utc')
    if not start_str:
        return None
    try:
        return datetime.fromisoformat(start_str.replace('Z', '+00:00'))
    except ValueError:
        return None

def to_local(dt_utc):
    try:
        from zoneinfo import ZoneInfo
        return dt_utc.astimezone(ZoneInfo("Europe/Bratislava"))
    except Exception:
        return dt_utc + timedelta(hours=1)

def get_weighted_avg(goals_list, decay=0.85):
    if not goals_list:
        return None
    recent = goals_list[-15:]
    n = len(recent)
    weights = [decay ** i for i in range(n)][::-1]
    return sum(g * w for g, w in zip(recent, weights)) / sum(weights)

# ---------------------------------------------------------------------------
# 1. Tréning: Stiahnutie histórie a výpočet parametrov
# ---------------------------------------------------------------------------
sezona = get_nhl_season()
print(f"Sťahujem históriu NHL pre sezónu {sezona}...")

season_prefix = str(sezona)
rows = []
seen_ids = set()
current = datetime(sezona, 10, 1)
end = datetime(sezona + 1, 6, 30)

while current <= end:
    date_str = current.strftime('%Y-%m-%d')
    try:
        data = fetch_schedule(date_str)
        for game in extract_games(data):
            gid = game.get('id')
            if gid in seen_ids:
                continue
            seen_ids.add(gid)
            if not str(gid).startswith(season_prefix) or game.get('gameType') not in (2, 3):
                continue
            if game.get('gameState') not in ('OFF', 'FINAL'):
                continue
            home_score, away_score = extract_score(game)
            home_abbrev = game.get('homeTeam', {}).get('abbrev')
            away_abbrev = game.get('awayTeam', {}).get('abbrev')
            if home_score is not None and away_score is not None and home_abbrev and away_abbrev:
                rows.append({'home': home_abbrev, 'away': away_abbrev, 'home_goals': home_score, 'away_goals': away_score})
    except Exception as e:
        print(f"Chyba pri {date_str}: {e}")
    current += timedelta(days=7)

df = pd.DataFrame(rows)
print(f"Získaných {len(df)} odohratých zápasov.")

if df.empty:
    print("Žiadne historické dáta – použijem ligové priemery.")
    league_avg = 3.0
    home_adv = 1.08
    attack_home, defense_home, attack_away, defense_away = {}, {}, {}, {}
else:
    # 1.1 Základné ligové parametre
    league_avg = (df['home_goals'].mean() + df['away_goals'].mean()) / 2
    home_adv = df['home_goals'].mean() / league_avg

    # 1.2 KALIBRÁCIA OVER/UNDER
    df['total_goals'] = df['home_goals'] + df['away_goals']
    podiel_over = (df['total_goals'] > 5.5).mean()
    print(f"Historický podiel Over 5.5: {podiel_over:.1%}")

    if podiel_over < 0.45:
        faktor = 0.92
        league_avg *= faktor
        print(f"Kalibrácia: Ligový priemer znížený na {league_avg:.2f} (faktor {faktor})")

    # 1.3 VÁŽENÉ PRIEMERY (FORMA)
    print("Počítam formu z posledných 15 zápasov...")
    home_goals_dict = defaultdict(list)
    home_conceded_dict = defaultdict(list)
    away_goals_dict = defaultdict(list)
    away_conceded_dict = defaultdict(list)

    for _, row in df.iterrows():
        home_goals_dict[row['home']].append(row['home_goals'])
        home_conceded_dict[row['home']].append(row['away_goals'])
        away_goals_dict[row['away']].append(row['away_goals'])
        away_conceded_dict[row['away']].append(row['home_goals'])

    # Surové pomery voči ligovému priemeru
    raw_attack_home = {team: (get_weighted_avg(g) or league_avg) / league_avg for team, g in home_goals_dict.items()}
    raw_defense_home = {team: (get_weighted_avg(g) or league_avg) / league_avg for team, g in home_conceded_dict.items()}
    raw_attack_away = {team: (get_weighted_avg(g) or league_avg) / league_avg for team, g in away_goals_dict.items()}
    raw_defense_away = {team: (get_weighted_avg(g) or league_avg) / league_avg for team, g in away_conceded_dict.items()}

    # 1.4 REGULARIZÁCIA (SHRINKAGE) + CLAMP
    # Stiahneme extrémy smerom k 1.0 a ohraničíme na 0.75 – 1.25
    SHRINK = 0.45
    MIN_RATIO, MAX_RATIO = 0.75, 1.25

    def regularize(val):
        v = 1.0 + (val - 1.0) * SHRINK
        return max(MIN_RATIO, min(MAX_RATIO, v))

    attack_home  = {t: regularize(v) for t, v in raw_attack_home.items()}
    defense_home = {t: regularize(v) for t, v in raw_defense_home.items()}
    attack_away  = {t: regularize(v) for t, v in raw_attack_away.items()}
    defense_away = {t: regularize(v) for t, v in raw_defense_away.items()}

    # Minimálna výhoda domácich (v NHL reálne ~1.06+)
    home_adv = max(home_adv, 1.06)

    print(f"Ligový priemer: {league_avg:.2f}, Výhoda domácich: {home_adv:.2f}")

# ---------------------------------------------------------------------------
# 2. Dnešné zápasy (36 hodinové okno)
# ---------------------------------------------------------------------------
teraz_utc = datetime.now(timezone.utc)
dnes_utc = teraz_utc.strftime('%Y-%m-%d')
zajtra_utc = (teraz_utc + timedelta(days=1)).strftime('%Y-%m-%d')
pozajtra_utc = (teraz_utc + timedelta(days=2)).strftime('%Y-%m-%d')

print(f"Aktuálny čas UTC: {teraz_utc.strftime('%Y-%m-%d %H:%M')}")

all_recent = []
for d in (dnes_utc, zajtra_utc, pozajtra_utc):
    try:
        data = fetch_schedule(d)
        all_recent.extend(extract_games(data))
    except Exception:
        pass

seen_ids_today = set()
unique_games = []
for game in all_recent:
    gid = game.get('id')
    if gid not in seen_ids_today:
        seen_ids_today.add(gid)
        unique_games.append(game)

okno_koniec = teraz_utc + timedelta(hours=36)
today_games = []
for game in unique_games:
    start = parse_start_time(game)
    if start and teraz_utc <= start <= okno_koniec:
        today_games.append(game)

today_games.sort(key=lambda g: parse_start_time(g) or teraz_utc)

if not today_games:
    print("V nasledujúcich 36 hodinách sa nehrajú žiadne zápasy NHL.")
    with open("predictions.json", "w", encoding="utf-8") as f:
        json.dump([], f)
    exit()

print(f"Našlo sa {len(today_games)} zápasov v nasledujúcich 36 hodinách.")

# ---------------------------------------------------------------------------
# 3. Predikcie (1X2 a Over/Under)
# ---------------------------------------------------------------------------
predictions = []

for game in today_games:
    home_team = game['homeTeam']['abbrev']
    away_team = game['awayTeam']['abbrev']

    a_h = attack_home.get(home_team, 1.0)
    d_h = defense_home.get(home_team, 1.0)
    a_a = attack_away.get(away_team, 1.0)
    d_a = defense_away.get(away_team, 1.0)

    # Výpočet xG + strop na rozumný interval (1.2 – 4.3 gólu)
    home_xg = a_h * d_a * home_adv * league_avg
    away_xg = a_a * d_h * league_avg

    home_xg = max(1.20, min(4.30, home_xg))
    away_xg = max(1.20, min(4.30, away_xg))

    max_goals = 10
    home_probs = poisson.pmf(range(max_goals + 1), home_xg)
    away_probs = poisson.pmf(range(max_goals + 1), away_xg)

    p_home, p_draw, p_away = 0.0, 0.0, 0.0
    p_under_5_5 = 0.0

    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob = home_probs[i] * away_probs[j]
            if i > j: p_home += prob
            elif i == j: p_draw += prob
            else: p_away += prob
            if i + j < 5.5: p_under_5_5 += prob

    total = p_home + p_draw + p_away
    if total > 0:
        p_home /= total; p_draw /= total; p_away /= total
        p_under_5_5 /= total

    p_over_5_5 = 1.0 - p_under_5_5

    # ÚROVEŇ ISTOTY PRE 1X2 (upravené prahy – bez 80% extrémy)
    max_prob_1x2 = max(p_home, p_draw, p_away)
    if max_prob_1x2 >= 0.52: uroven_1x2 = "VYSOKA"
    elif max_prob_1x2 >= 0.45: uroven_1x2 = "STREDNA"
    else: uroven_1x2 = "NIZKA"

    # ÚROVEŇ ISTOTY PRE OVER/UNDER
    max_prob_ou = max(p_under_5_5, p_over_5_5)
    tip_ou = "UNDER 5.5" if p_under_5_5 > p_over_5_5 else "OVER 5.5"

    if max_prob_ou >= 0.56: uroven_ou = "VYSOKA"
    elif max_prob_ou >= 0.51: uroven_ou = "STREDNA"
    else: uroven_ou = "NIZKA"

    start_utc = parse_start_time(game)
    start_sk = to_local(start_utc) if start_utc else None

    predictions.append({
        "zaciatok_sk": start_sk.strftime('%Y-%m-%d %H:%M') if start_sk else None,
        "domaci": home_team,
        "hostia": away_team,
        "predikcia_1X2": {
            "uroven_istoty": uroven_1x2,
            "vyhra_doma": round(float(p_home), 3),
            "remiza": round(float(p_draw), 3),
            "vyhra_hosti": round(float(p_away), 3)
        },
        "predikcia_over_under_5_5": {
            "uroven_istoty": uroven_ou,
            "tip": tip_ou,
            "sanca_under": round(float(p_under_5_5), 3),
            "sanca_over": round(float(p_over_5_5), 3)
        }
    })

with open("predictions.json", "w", encoding="utf-8") as f:
    json.dump(predictions, f, ensure_ascii=False, indent=2)

print(f"Uložených {len(predictions)} predikcií (1X2 + Over/Under).")
for p in predictions:
    print(f"  {p['zaciatok_sk']} SK | {p['domaci']} vs {p['hostia']}")
    print(f"    1X2: [{p['predikcia_1X2']['uroven_istoty']}] "
          f"{p['predikcia_1X2']['vyhra_doma']:.0%} / {p['predikcia_1X2']['remiza']:.0%} / {p['predikcia_1X2']['vyhra_hosti']:.0%}")
    print(f"    O/U: [{p['predikcia_over_under_5_5']['uroven_istoty']}] "
          f"{p['predikcia_over_under_5_5']['tip']} (Under: {p['predikcia_over_under_5_5']['sanca_under']:.0%}, Over: {p['predikcia_over_under_5_5']['sanca_over']:.0%})")

# ---------------------------------------------------------------------------
# 4. Odoslanie notifikácie na Telegram
# ---------------------------------------------------------------------------
def send_telegram_notification(predictions_list):
    bot_token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")

    if not bot_token or not chat_id:
        print("Telegram tokeny nie sú nastavené, preskakujem notifikáciu.")
        return

    sprava = "🏒 *Denné NHL predikcie* 🏒\n\n"
    pocet_tipov = 0

    for p in predictions_list:
        if p['predikcia_1X2']['uroven_istoty'] in ('VYSOKA', 'STREDNA') or \
           p['predikcia_over_under_5_5']['uroven_istoty'] in ('VYSOKA', 'STREDNA'):

            sprava += f"*{p['domaci']} vs {p['hostia']}* ({p['zaciatok_sk']} SK)\n"
            sprava += f"  1X2: [{p['predikcia_1X2']['uroven_istoty']}] " \
                      f"{p['predikcia_1X2']['vyhra_doma']:.0%} / " \
                      f"{p['predikcia_1X2']['remiza']:.0%} / " \
                      f"{p['predikcia_1X2']['vyhra_hosti']:.0%}\n"
            sprava += f"  O/U: [{p['predikcia_over_under_5_5']['uroven_istoty']}] " \
                      f"{p['predikcia_over_under_5_5']['tip']}\n\n"
            pocet_tipov += 1

    if pocet_tipov == 0:
        sprava += "Dnes nie sú žiadne tipy s vysokou alebo strednou istotou."

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": sprava,
        "parse_mode": "Markdown"
    }

    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        print("Telegram notifikácia bola úspešne odoslaná.")
    except Exception as e:
        print(f"Chyba pri odosielaní Telegram notifikácie: {e}")

send_telegram_notification(predictions)
