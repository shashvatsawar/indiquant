"""NSE India Trading Calendar with actual exchange holidays and special sessions.

Ensures market holidays are NEVER mistakenly flagged as missing trading candles.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta

import pandas as pd

# Official NSE Capital Market closed holidays (2018-2026)
# Source: NSE Circulars (Equity segment trading holidays)
NSE_HOLIDAYS: set[date] = {
    # 2018
    date(2018, 1, 26), date(2018, 2, 13), date(2018, 3, 2), date(2018, 3, 29),
    date(2018, 3, 30), date(2018, 5, 1), date(2018, 8, 15), date(2018, 8, 22),
    date(2018, 9, 13), date(2018, 9, 20), date(2018, 10, 2), date(2018, 10, 18),
    date(2018, 11, 7), date(2018, 11, 8), date(2018, 11, 23), date(2018, 12, 25),
    # 2019
    date(2019, 3, 4), date(2019, 3, 21), date(2019, 4, 17), date(2019, 4, 19),
    date(2019, 4, 29), date(2019, 5, 1), date(2019, 6, 5), date(2019, 8, 12),
    date(2019, 8, 15), date(2019, 9, 2), date(2019, 9, 10), date(2019, 10, 2),
    date(2019, 10, 8), date(2019, 10, 21), date(2019, 10, 28), date(2019, 11, 12),
    date(2019, 12, 25),
    # 2020
    date(2020, 2, 21), date(2020, 3, 10), date(2020, 4, 2), date(2020, 4, 6),
    date(2020, 4, 10), date(2020, 4, 14), date(2020, 5, 1), date(2020, 5, 25),
    date(2020, 10, 2), date(2020, 11, 16), date(2020, 11, 30), date(2020, 12, 25),
    # 2021
    date(2021, 1, 26), date(2021, 3, 11), date(2021, 3, 29), date(2021, 4, 2),
    date(2021, 4, 14), date(2021, 4, 21), date(2021, 5, 13), date(2021, 7, 21),
    date(2021, 8, 19), date(2021, 9, 10), date(2021, 10, 15), date(2021, 11, 4),
    date(2021, 11, 5), date(2021, 11, 19),
    # 2022
    date(2022, 1, 26), date(2022, 3, 1), date(2022, 3, 18), date(2022, 4, 14),
    date(2022, 4, 15), date(2022, 5, 3), date(2022, 8, 9), date(2022, 8, 15),
    date(2022, 8, 31), date(2022, 10, 5), date(2022, 10, 24), date(2022, 10, 26),
    date(2022, 11, 8),
    # 2023
    date(2023, 1, 26), date(2023, 3, 7), date(2023, 3, 30), date(2023, 4, 4),
    date(2023, 4, 7), date(2023, 4, 14), date(2023, 5, 1), date(2023, 6, 29),
    date(2023, 8, 15), date(2023, 9, 19), date(2023, 10, 2), date(2023, 10, 24),
    date(2023, 11, 14), date(2023, 11, 27), date(2023, 12, 25),
    # 2024
    date(2024, 1, 22), date(2024, 1, 26), date(2024, 3, 8), date(2024, 3, 25),
    date(2024, 3, 29), date(2024, 4, 11), date(2024, 4, 17), date(2024, 5, 1),
    date(2024, 5, 20), date(2024, 6, 17), date(2024, 7, 17), date(2024, 8, 15),
    date(2024, 10, 2), date(2024, 11, 1), date(2024, 11, 15), date(2024, 11, 20),
    date(2024, 12, 25),
    # 2025
    date(2025, 2, 26), date(2025, 3, 14), date(2025, 3, 31), date(2025, 4, 10),
    date(2025, 4, 14), date(2025, 4, 18), date(2025, 5, 1), date(2025, 8, 15),
    date(2025, 8, 27), date(2025, 10, 2), date(2025, 10, 21), date(2025, 10, 22),
    date(2025, 11, 5), date(2025, 12, 25),
    # 2026
    date(2026, 1, 15), date(2026, 1, 26), date(2026, 3, 3), date(2026, 3, 26), date(2026, 3, 31),
    date(2026, 4, 3), date(2026, 4, 14), date(2026, 5, 1), date(2026, 5, 28),
    date(2026, 6, 26), date(2026, 9, 14), date(2026, 10, 2), date(2026, 10, 20),
    date(2026, 11, 10), date(2026, 11, 24), date(2026, 12, 25),
}

# Known special trading sessions (Union Budget / DR Saturdays & Diwali Muhurat evening sessions)
NSE_SPECIAL_SESSIONS: set[date] = {
    date(2018, 11, 7),  # Diwali Muhurat Trading
    date(2020, 2, 1),   # Union Budget Saturday
    date(2021, 11, 4),  # Diwali Muhurat Trading
    date(2022, 10, 24), # Diwali Muhurat Trading
    date(2024, 1, 20),  # Special live trading Saturday
    date(2024, 3, 2),   # Disaster recovery special session
    date(2024, 5, 18),  # Disaster recovery special session
    date(2024, 11, 1),  # Diwali Muhurat Trading
    date(2025, 2, 1),   # Union Budget Saturday
    date(2025, 10, 21), # Diwali Muhurat Trading
}


class NSETradingCalendar:
    """Exchange trading calendar for NSE India."""

    def __init__(
        self,
        extra_holidays: Iterable[date] | None = None,
        special_sessions: Iterable[date] | None = None,
    ) -> None:
        self.holidays: set[date] = set(NSE_HOLIDAYS)
        if extra_holidays:
            self.holidays.update(extra_holidays)
        self.special_sessions: set[date] = set(NSE_SPECIAL_SESSIONS)
        if special_sessions:
            self.special_sessions.update(special_sessions)

    def is_trading_day(self, d: date | pd.Timestamp) -> bool:
        dt = d.date() if isinstance(d, pd.Timestamp) else d
        if dt in self.special_sessions:
            return True
        if dt.weekday() >= 5:  # Saturday / Sunday
            return False
        return dt not in self.holidays

    def trading_days(self, start: date | str, end: date | str) -> list[date]:
        s = pd.Timestamp(start).date()
        e = pd.Timestamp(end).date()
        days: list[date] = []
        cur = s
        while cur <= e:
            if self.is_trading_day(cur):
                days.append(cur)
            cur += timedelta(days=1)
        return days

    def next_trading_day(self, d: date | pd.Timestamp) -> date:
        dt = (d.date() if isinstance(d, pd.Timestamp) else d) + timedelta(days=1)
        while not self.is_trading_day(dt):
            dt += timedelta(days=1)
        return dt

    def previous_trading_day(self, d: date | pd.Timestamp) -> date:
        dt = (d.date() if isinstance(d, pd.Timestamp) else d) - timedelta(days=1)
        while not self.is_trading_day(dt):
            dt -= timedelta(days=1)
        return dt

    def month_end_trading_days(self, start: date | str, end: date | str) -> list[date]:
        days = self.trading_days(start, end)
        if not days:
            return []
        result: list[date] = []
        for idx in range(len(days) - 1):
            if days[idx].month != days[idx + 1].month:
                result.append(days[idx])
        # Include the final date only if it is the actual last trading day of its calendar month
        last = days[-1]
        if self.next_trading_day(last).month != last.month:
            result.append(last)
        return result

    def monthly_fno_expiry_days(self, start: date | str, end: date | str) -> list[date]:
        """Return last Thursday (or preceding trading day if holiday) of each month."""
        days = self.trading_days(start, end)
        if not days:
            return []
        by_ym: dict[tuple[int, int], list[date]] = {}
        for d in days:
            by_ym.setdefault((d.year, d.month), []).append(d)
        expiries: list[date] = []
        for (_, _), month_days in sorted(by_ym.items()):
            # Find last calendar Thursday of the month
            last_day = month_days[-1]
            cur = date(last_day.year, last_day.month, last_day.day)
            # Move forward to actual calendar month end
            next_month = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
            cal_end = next_month - timedelta(days=1)
            d = cal_end
            while d.weekday() != 3:  # Thursday == 3
                d -= timedelta(days=1)
            # If Thursday is a holiday, NSE expiry shifts to preceding trading day
            while not self.is_trading_day(d):
                d -= timedelta(days=1)
            if month_days[0] <= d <= month_days[-1]:
                expiries.append(d)
        return expiries
