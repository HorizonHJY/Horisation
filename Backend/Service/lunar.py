"""Date-only Chinese calendar conversion; birthday anniversaries have safe fallbacks."""
from datetime import date
from lunar_python import Lunar, LunarYear, Solar
from lunar_python.util import LunarUtil


def lunar_to_solar(year, month, day, leap=False):
    """Use the regular month if a leap month is absent, and 29 for missing 30."""
    try:
        if not (1 <= month <= 12 and 1 <= day <= 30):
            return None
        signed_month = -month if leap and LunarYear.fromYear(year).getLeapMonth() == month else month
        # Trying the exact date first also handles library exceptions on short months.
        for candidate in (day, 29) if day == 30 else (day,):
            try:
                solar = Lunar.fromYmd(year, signed_month, candidate).getSolar()
                return date(solar.getYear(), solar.getMonth(), solar.getDay())
            except Exception:
                continue
    except Exception:
        pass
    return None


def solar_to_lunar(value):
    lunar = Solar.fromYmd(value.year, value.month, value.day).getLunar()
    return lunar.getYear(), abs(lunar.getMonth()), lunar.getDay(), lunar.getMonth() < 0


def lunar_year_of(value):
    return solar_to_lunar(value)[0]


def lunar_label_zh(month, day, leap=False):
    return ('闰' if leap else '') + LunarUtil.MONTH[month] + '月' + LunarUtil.DAY[day]


def lunar_label_en(month, day, leap=False):
    return f'{month}/{day}' + (' (leap)' if leap else '')
