"""Generates a synthetic labelled URL dataset (url,label). 0 = legitimate, 1 = phishing.
The URLs are made up from patterns; they are NOT real phishing links."""
import random
import pandas as pd

random.seed(42)

LEGIT_DOMAINS = [
    "google.com", "youtube.com", "wikipedia.org", "github.com", "microsoft.com",
    "apple.com", "amazon.com", "linkedin.com", "stackoverflow.com", "nasa.gov",
    "bbc.co.uk", "nytimes.com", "khanacademy.org", "python.org", "mozilla.org",
    "reddit.com", "medium.com", "coursera.org", "mit.edu", "harvard.edu",
    "paypal.com", "dropbox.com", "adobe.com", "netflix.com", "spotify.com",
    "flipkart.com", "irctc.co.in", "sbi.co.in", "hdfcbank.com", "gov.in",
]
LEGIT_PATHS = [
    "", "", "", "about", "contact", "products", "support", "docs/getting-started",
    "blog/2024/new-features", "news/world", "login", "account/settings", "signin",
    "help/articles/1234", "downloads", "search", "courses/python", "pricing",
    "wiki/Science", "feed", "careers", "privacy", "terms",
]
LEGIT_QUERIES = ["", "", "", "", "?q=python", "?id=42", "?ref=home&lang=en", "?page=2"]

BRANDS = ["paypal", "amazon", "apple", "microsoft", "google", "netflix", "sbi",
          "hdfc", "facebook", "instagram", "dropbox", "whatsapp"]
WORDS = ["login", "verify", "update", "secure", "account", "banking", "password",
         "signin", "confirm", "wallet", "bonus", "free", "urgent", "recover", "suspend"]
BAD_TLDS = ["xyz", "top", "info", "site", "online", "club", "net", "tk", "ml", "cc"]
PHISH_PATHS = ["login", "verify/account", "update/password", "secure/signin",
               "confirm", "claim", "account/urgent", "webscr", "recover/id",
               "home", "index.php", "wp-content/auth", "mail/inbox", ""]


def rand_token(n=6):
    return "".join(random.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(n))


def legit_url():
    scheme = "https" if random.random() < 0.85 else "http"
    host = random.choice(LEGIT_DOMAINS)
    if random.random() < 0.6:
        host = "www." + host
    elif random.random() < 0.2:
        host = random.choice(["docs", "support", "mail", "blog"]) + "." + host
    path = random.choice(LEGIT_PATHS)
    return f"{scheme}://{host}/{path}{random.choice(LEGIT_QUERIES)}".rstrip("/")


def phishing_url():
    # more phishing URLs use HTTPS now, so the model cannot rely on uses_https alone
    scheme = "https" if random.random() < 0.4 else "http"
    kind = random.choice(["ip", "brand", "words", "subdomain", "at", "encoded", "clean"])
    path = random.choice(PHISH_PATHS)
    query = random.choice(["", "", "?session=" + rand_token(), "?id=1&verify=true&user=" + rand_token(4)])
    tld = random.choice(BAD_TLDS)

    if kind == "ip":
        host = ".".join(str(random.randint(1, 254)) for _ in range(4))
    elif kind == "brand":
        host = f"{random.choice(BRANDS)}-{random.choice(WORDS)}.{rand_token(5)}.{tld}"
    elif kind == "words":
        host = f"{random.choice(WORDS)}-{random.choice(WORDS)}-{random.choice(BRANDS)}.{tld}"
    elif kind == "subdomain":
        host = f"{random.choice(WORDS)}.{random.choice(BRANDS)}.{random.choice(WORDS)}.{rand_token(6)}.{tld}"
    elif kind == "at":
        host = f"{random.choice(LEGIT_DOMAINS)}@{rand_token(7)}.{tld}"
    elif kind == "encoded":
        host = f"{rand_token(8)}.{tld}"
        path = path.replace("login", "%6cogin").replace("account", "acc%6funt") or "%6cogin"
    else:  # clean-looking, hard case
        host = f"{rand_token(random.randint(5, 9))}.{tld}"
        path = random.choice(["home", "index.html", "page", ""])
        query = ""
    return f"{scheme}://{host}/{path}{query}".rstrip("/")


def build(n_each=1500):
    rows = set()
    while sum(1 for _, l in rows if l == 0) < n_each:
        rows.add((legit_url(), 0))
    while sum(1 for _, l in rows if l == 1) < n_each:
        rows.add((phishing_url(), 1))
    df = pd.DataFrame(sorted(rows), columns=["url", "label"])
    return df.sample(frac=1, random_state=42).reset_index(drop=True)


if __name__ == "__main__":
    df = build()
    df.to_csv("dataset.csv", index=False)
    print(df["label"].value_counts())
    print(df.head(10).to_string())
