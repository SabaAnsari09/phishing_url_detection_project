
import ipaddress
import re
from urllib.parse import parse_qs, urlparse

FEATURE_NAMES = [
    "url_length",
    "domain_length",
    "dots",
    "hyphens",
    "digits",
    "special_characters",
    "subdomains",
    "has_ip_address",
    "uses_https",
    "suspicious_keywords",
    "has_at_symbol",
    "url_encoding",
    "query_parameters",
]

SUSPICIOUS_WORDS = [
    "login", "verify", "update", "secure",
    "account", "banking", "password", "signin",
    "confirm", "wallet", "bonus", "free",
    "urgent", "webscr", "recover", "suspend",
]

SPECIAL_CHARACTERS = set("@#$%&=;:'\"[](){}+*,!~\\")


def _parsed(url):
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url

    try:
        return urlparse(url)
    except ValueError:
        return urlparse("")


def _is_ip(host):
    try:
        ipaddress.ip_address(host)
        return 1
    except ValueError:
        return 0


def extract_features(url):
    value = str(url).strip()
    parsed = _parsed(value)

    try:
        host = (parsed.hostname or "").lower()
    except ValueError:
        host = ""

    lower = value.lower()

    return {
        "url_length": len(value),
        "domain_length": len(host),
        "dots": value.count("."),
        "hyphens": value.count("-"),
        "digits": sum(c.isdigit() for c in value),
        "special_characters": sum(
            c in SPECIAL_CHARACTERS for c in value
        ),
        "subdomains": max(host.count(".") - 1, 0),
        "has_ip_address": _is_ip(host),
        "uses_https": int(parsed.scheme.lower() == "https"),
        "suspicious_keywords": sum(
            word in lower for word in SUSPICIOUS_WORDS
        ),
        "has_at_symbol": int("@" in value),
        "url_encoding": len(
            re.findall(r"%[0-9a-fA-F]{2}", value)
        ),
        "query_parameters": len(
            parse_qs(parsed.query, keep_blank_values=True)
        ),
    }
