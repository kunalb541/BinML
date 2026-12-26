"""Keep a TNS type attached to its own designation across sources and visits."""
from __future__ import annotations

from itertools import chain
import re


def designation(name):
    """AT and SN prefixes can change while the designation stays the same."""
    return re.sub(r"^(?:AT|SN)\s*(?=\d{4})", "", str(name or "").strip().upper())


def merged_tns_type(old_name, old_type, new_name, new_type):
    """Ignore orphan types. A change of designation invalidates the old type."""
    if not designation(new_name):
        return old_type
    if new_type and str(new_type).strip():
        return new_type
    return old_type if designation(old_name) == designation(new_name) else None


def fink_tns(sources_newest_first, obj, clean):
    """Look up a type only for the most recent named source."""
    name = None
    for row in chain(sources_newest_first, (obj,)):
        candidate = clean(row.get("f:xm_tns_fullname"))
        if not candidate:
            continue
        name = name or candidate
        if designation(candidate) == designation(name):
            typ = clean(row.get("f:xm_tns_type"))
            if typ:
                return name, typ
    return name, None
