import re, time, pathlib, requests
from urllib.parse import urljoin
from bs4 import BeautifulSoup

PAGE = "https://www.icmr.gov.in/standard-treatment-workflows-stws"
OUT = pathlib.Path("data/raw"); OUT.mkdir(parents=True, exist_ok=True)
SKIP_BUNDLES = True          # skip "<specialty>_all.pdf" bundles (huge, duplicate content)
MAX_MB = 15                  # skip anything larger than this
HEADERS = {"User-Agent": "Mozilla/5.0 (research download script)"}

html = requests.get(PAGE, headers=HEADERS, timeout=60).text
soup = BeautifulSoup(html, "html.parser")

urls = sorted({urljoin(PAGE, a["href"]) for a in soup.find_all("a", href=True)
               if a["href"].lower().endswith(".pdf")})
print(f"Found {len(urls)} unique PDF links")

for url in urls:
    raw_name = url.rsplit("/", 1)[-1]
    clean = re.sub(r"^\d+_", "", raw_name)          # drop timestamp prefix
    if SKIP_BUNDLES and clean.lower().endswith("_all.pdf"):
        print("skip bundle:", clean); continue
    dest = OUT / clean
    if dest.exists():
        print("exists:", clean); continue
    try:
        size = int(requests.head(url, headers=HEADERS, timeout=30).headers.get("Content-Length", 0))
        if size and size > MAX_MB * 1024 * 1024:
            print(f"skip large ({size/1e6:.0f} MB):", clean); continue
        r = requests.get(url, headers=HEADERS, timeout=120); r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"saved {clean} ({len(r.content)/1e3:.0f} KB)")
    except Exception as e:
        print("FAILED", clean, e)
    time.sleep(0.5)                                  # be polite to the server
