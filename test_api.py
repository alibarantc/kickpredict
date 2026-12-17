"""Çalıştırma: python test_api.py   veya   python test_api.py 2024"""
import os
import sys
from datetime import datetime
from pathlib import Path
from time import sleep

import requests
from dotenv import load_dotenv

LEAGUES = {203: "Süper Lig", 39: "Premier League", 140: "La Liga",
           78: "Bundesliga", 135: "Serie A", 61: "Ligue 1"}
BASE = "https://v3.football.api-sports.io/"


def get(key, path, **params):
    response = requests.get(BASE + path, params=params, timeout=25,
                            headers={"x-apisports-key": key}, allow_redirects=False)
    response.raise_for_status()
    data = response.json()
    if data.get("errors"):
        errors = data["errors"]
        if isinstance(errors, dict) and "plan" in errors:
            raise PermissionError(str(errors["plan"]).replace(key, "***"))
        raise ValueError("API hata döndürdü")
    return data["response"]


def check(key, year):
    print(f"Sezon {year}/{year+1}")
    # Kapsam bayrakları tek başına maç verisinin varlığını kanıtlamaz.
    records = get(key, "leagues", season=year)
    ids = {item["league"]["id"] for item in records}
    for league, name in LEAGUES.items():
        if league not in ids:
            print(name, "lig listesinde bulunamadı")
            continue
        try:
            sleep(7)
            matches = get(key, "fixtures", league=league, season=year, status="FT")
            if not matches:
                print(name, "tamamlanmış maç yok")
                continue
            fixture = max(matches, key=lambda m: m["fixture"]["timestamp"])["fixture"]
            print(name, fixture["date"][:10], fixture["id"], flush=True)
            for path in ["fixtures/players", "injuries", "fixtures/lineups", "fixtures/statistics"]:
                # Ücretsiz hesabın dakika kotasını aşmamak için istekleri arala.
                sleep(7)
                try:
                    rows = get(key, path, fixture=fixture["id"])
                    if path == "fixtures/players":
                        count = sum(len(r.get("players", [])) for r in rows)
                    elif path == "fixtures/lineups":
                        count = sum(len(r.get("startXI", [])) for r in rows)
                    elif path == "fixtures/statistics":
                        count = sum(len(r.get("statistics", [])) for r in rows)
                    else:
                        count = len(rows)
                    print(" ", path, count if count else "boş yanıt", flush=True)
                except (requests.RequestException, ValueError, KeyError):
                    print(" ", path, "istek başarısız")
        except (requests.RequestException, ValueError, KeyError):
            print(name, "maç sorgusu başarısız")


def main():
    load_dotenv(Path(__file__).with_name(".env"))
    key = os.getenv("API_FOOTBALL_KEY", "").strip()
    if not key:
        sys.exit(".env içinde API_FOOTBALL_KEY eksik.")
    today = datetime.now()
    year = int(sys.argv[1]) if len(sys.argv) > 1 else today.year - int(today.month < 7)
    try:
        check(key, year)
    except PermissionError as error:
        print("Plan kısıtı:", error)
    except (requests.RequestException, ValueError, KeyError):
        print("Bağlantı veya API hatası. Anahtarı ve kotayı kontrol et.")
    finally:
        try:
            quota = get(key, "status")["requests"]
            print("Kalan günlük istek:", quota["limit_day"] - quota["current"])
        except (requests.RequestException, ValueError, KeyError, PermissionError):
            print("Kota okunamadı.")


if __name__ == "__main__":
    main()
