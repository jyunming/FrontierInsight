"""How long a study waits for a model's usage limit to end before it goes on by itself.

A provider that ends a call on a usage limit often says when the limit ends ("try again at 2:53 PM", "resets 2:30am
(Europe/Brussels)"). When that is near (:data:`LONGEST_S`), FI waits and resumes the study as a person would
(``launch.py:run_one``). A limit without a time, one that ends later, an empty balance and a refused sign-in stop the study as
before: nobody knows when to go on, or only a person can change it.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

#: A limit of a few hours (a session's) is waited for; one of days (a week's) is a person's to decide on.
LONGEST_S = 6 * 3600
#: The provider's clock and this computer's differ a little, and the text names a minute, not a second.
MARGIN_S = 120

_TIME = r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<half>[ap]\.?m\b\.?)?"
_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_WHEN = re.compile(rf"(?:(?P<month>[a-z]{{3,9}})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(?:(?P<year>20\d\d)\s*,?\s*)?(?:at\s+)?)?{_TIME}", re.I)
_ZONE = re.compile(r"(?P<before>.*?)\s*\((?P<zone>[A-Za-z_]+(?:/[A-Za-z_+\-0-9]+)*)\)")


def ends_at(text: str, now: dt.datetime) -> dt.datetime | None:
    """When the limit ends that ``text`` (the provider's own) tells of, on this computer's clock unless it names a time zone: a
    time with no date is the next one after ``now`` (an aware time). ``None`` when it names none, or one FI cannot read with
    certainty."""
    from .provider import limit_resumes_at

    said = limit_resumes_at(text)
    if not said:
        return None
    zone: dt.tzinfo | None = None
    if z := _ZONE.match(text[text.find(said):].splitlines()[0]):    # the zone is in what was read as the time, or right after it
        if z["before"].strip() in (said, said.partition("(")[0].strip()):
            said = z["before"].strip()
            try:
                import zoneinfo

                zone = zoneinfo.ZoneInfo(z["zone"])
            except Exception:  # noqa: BLE001 -- a zone this computer does not know: the time cannot be told
                return None
    m = _WHEN.fullmatch(said)
    if m is None or (m["minute"] is None and m["half"] is None):
        return None
    # A clock time is counted on the wall clock and only then placed on a zone: between now and then the clocks may change.
    here = now.astimezone(zone).replace(tzinfo=None)
    hour, half = int(m["hour"]), (m["half"] or "").lower()
    if half:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if half.startswith("p") else 0)
    try:
        when = here.replace(hour=hour, minute=int(m["minute"] or 0), second=0, microsecond=0)
        if m["month"]:
            when = when.replace(year=int(m["year"] or here.year), month=_MONTHS.index(m["month"][:3].lower()) + 1, day=int(m["day"]))
            if not m["year"] and when < here - dt.timedelta(days=180):
                when = when.replace(year=here.year + 1)
        elif when <= here - dt.timedelta(seconds=MARGIN_S):      # a minute that has just begun is now, not tomorrow
            when += dt.timedelta(days=1)
    except ValueError:
        return None
    return when.replace(tzinfo=zone) if zone is not None else when.astimezone()


def goes_on_at(stop: BaseException, now: dt.datetime) -> dt.datetime | None:
    """When a study that ended with ``stop`` is to go on by itself, or ``None`` when it is not: only after a usage limit that
    ends within :data:`LONGEST_S`."""
    from .engine_base import ModelUnavailable
    from .provider import billing_stop, blocked_stop, is_auth_error

    limit: Any = stop.__cause__
    if not isinstance(stop, ModelUnavailable) or limit is None:
        return None
    if is_auth_error(limit) or billing_stop(limit, str(getattr(limit, "provider", "") or "")) or blocked_stop(limit):
        return None
    when = ends_at(str(limit), now)
    if when is None or not -MARGIN_S <= (when - now).total_seconds() <= LONGEST_S:
        return None
    return when + dt.timedelta(seconds=MARGIN_S)


__all__ = ["LONGEST_S", "MARGIN_S", "ends_at", "goes_on_at"]
