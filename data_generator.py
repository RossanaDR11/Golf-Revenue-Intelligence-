import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

COURSE_NAME = "Costa del Sol Golf Club"
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 31)

NATIONALITIES = {
    "Spanish": 0.35, "British": 0.22, "German": 0.12,
    "Swedish": 0.08, "Dutch": 0.07, "French": 0.06,
    "American": 0.05, "Other": 0.05
}

TIME_SLOTS = [
    "07:00", "07:30", "08:00", "08:30", "09:00", "09:30",
    "10:00", "10:30", "11:00", "11:30", "12:00", "12:30",
    "13:00", "13:30", "14:00", "14:30", "15:00", "15:30",
    "16:00", "16:30", "17:00"
]

BASE_WEEKDAY_PRICE = 65
BASE_WEEKEND_PRICE = 95
MEMBER_DISCOUNT = 0.30

REFERRAL_SOURCES = {
    "Direct": 0.28, "GolfNow": 0.22, "Hotel Referral": 0.18,
    "Member Referral": 0.15, "Website": 0.12, "Tour Operator": 0.05
}

WEATHER_CONDITIONS = {
    "Sunny": 0.55, "Partly Cloudy": 0.25, "Overcast": 0.12,
    "Light Rain": 0.06, "Strong Wind": 0.02
}

WEATHER_DEMAND_FACTOR = {
    "Sunny": 1.20, "Partly Cloudy": 1.05, "Overcast": 0.90,
    "Light Rain": 0.50, "Strong Wind": 0.40
}

SEASON_FACTOR = {
    1: 0.75, 2: 0.80, 3: 1.05, 4: 1.20, 5: 1.15, 6: 0.90,
    7: 0.70, 8: 0.65, 9: 1.10, 10: 1.25, 11: 1.10, 12: 0.85
}

SPANISH_HOLIDAYS_2023 = [
    datetime(2023, 1, 6), datetime(2023, 4, 7), datetime(2023, 5, 1),
    datetime(2023, 8, 15), datetime(2023, 10, 12), datetime(2023, 11, 1),
    datetime(2023, 12, 6), datetime(2023, 12, 8), datetime(2023, 12, 25)
]
SPANISH_HOLIDAYS_2024 = [
    datetime(2024, 1, 1), datetime(2024, 1, 6), datetime(2024, 3, 29),
    datetime(2024, 5, 1), datetime(2024, 8, 15), datetime(2024, 10, 12),
    datetime(2024, 11, 1), datetime(2024, 12, 6), datetime(2024, 12, 25)
]
ALL_HOLIDAYS = SPANISH_HOLIDAYS_2023 + SPANISH_HOLIDAYS_2024


def generate_player_base(n=320):
    players = []
    for i in range(n):
        nationality = random.choices(
            list(NATIONALITIES.keys()),
            weights=list(NATIONALITIES.values())
        )[0]
        is_member = random.random() < 0.35
        handicap = round(np.random.normal(18, 8), 1)
        handicap = max(0, min(36, handicap))
        age = int(np.random.normal(52, 12))
        age = max(25, min(80, age))
        players.append({
            "player_id": f"P{i+1:04d}",
            "nationality": nationality,
            "is_member": is_member,
            "handicap": handicap,
            "age": age,
            "join_date": START_DATE - timedelta(days=random.randint(0, 1800))
        })
    return pd.DataFrame(players)


def generate_bookings(players_df):
    bookings = []
    booking_id = 1
    current = START_DATE

    while current <= END_DATE:
        is_weekend = current.weekday() >= 5
        is_holiday = current in ALL_HOLIDAYS
        month = current.month
        season_f = SEASON_FACTOR[month]

        weather = random.choices(
            list(WEATHER_CONDITIONS.keys()),
            weights=list(WEATHER_CONDITIONS.values())
        )[0]
        weather_f = WEATHER_DEMAND_FACTOR[weather]

        base_slots = 18 if is_weekend or is_holiday else 11
        n_rounds = int(base_slots * season_f * weather_f * np.random.uniform(0.7, 1.15))
        n_rounds = max(2, min(21, n_rounds))

        selected_slots = random.sample(TIME_SLOTS, min(n_rounds, len(TIME_SLOTS)))

        for slot in selected_slots:
            player = players_df.sample(1).iloc[0]
            group_size = random.choices([1, 2, 3, 4], weights=[0.10, 0.25, 0.30, 0.35])[0]

            base_price = BASE_WEEKEND_PRICE if (is_weekend or is_holiday) else BASE_WEEKDAY_PRICE
            if player["is_member"]:
                price = base_price * (1 - MEMBER_DISCOUNT)
            else:
                price = base_price * np.random.uniform(0.92, 1.08)

            # Surge pricing for peak hours (9-12)
            hour = int(slot.split(":")[0])
            if 9 <= hour <= 12:
                price *= 1.15
            elif hour >= 15:
                price *= 0.88

            price = round(price, 2)
            total_revenue = round(price * group_size, 2)

            referral = random.choices(
                list(REFERRAL_SOURCES.keys()),
                weights=list(REFERRAL_SOURCES.values())
            )[0]

            buggy_rental = random.random() < 0.65
            extras = round(buggy_rental * 18 * group_size + random.uniform(0, 15) * group_size, 2)

            bookings.append({
                "booking_id": f"B{booking_id:05d}",
                "date": current.strftime("%Y-%m-%d"),
                "time_slot": slot,
                "player_id": player["player_id"],
                "nationality": player["nationality"],
                "is_member": player["is_member"],
                "group_size": group_size,
                "green_fee_per_person": price,
                "green_fee_total": round(price * group_size, 2),
                "extras_revenue": extras,
                "total_revenue": round(total_revenue + extras, 2),
                "weather": weather,
                "day_type": "Holiday" if is_holiday else ("Weekend" if is_weekend else "Weekday"),
                "month": month,
                "month_name": current.strftime("%B"),
                "week_day": current.strftime("%A"),
                "referral_source": referral,
                "buggy_rental": buggy_rental,
                "season": (
                    "Winter" if month in [12, 1, 2] else
                    "Spring" if month in [3, 4, 5] else
                    "Summer" if month in [6, 7, 8] else "Autumn"
                )
            })
            booking_id += 1

        current += timedelta(days=1)

    return pd.DataFrame(bookings)


def generate_competitor_data():
    competitors = {
        "Costa del Sol GC (You)": {"avg_green_fee": 78, "rounds_per_year": 9800, "members": 320, "rating": 4.3},
        "Marbella Golf Resort": {"avg_green_fee": 95, "rounds_per_year": 12400, "members": 480, "rating": 4.6},
        "Málaga Golf Club": {"avg_green_fee": 65, "rounds_per_year": 7200, "members": 260, "rating": 4.1},
        "Estepona Golf": {"avg_green_fee": 72, "rounds_per_year": 8100, "members": 290, "rating": 4.2},
        "Torrequebrada Golf": {"avg_green_fee": 88, "rounds_per_year": 10200, "members": 380, "rating": 4.4},
    }
    return pd.DataFrame(competitors).T.reset_index().rename(columns={"index": "club"})


def load_all_data():
    players = generate_player_base(320)
    bookings = generate_bookings(players)
    bookings["date"] = pd.to_datetime(bookings["date"])
    competitors = generate_competitor_data()
    return bookings, players, competitors
