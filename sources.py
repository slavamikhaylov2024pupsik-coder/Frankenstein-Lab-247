import random, re, urllib.request, urllib.parse, xml.etree.ElementTree as ET
import requests

u = lambda c: "".join(map(chr, c))
ARXIV = u([104,116,116,112,58,47,47,101,120,112,111,114,116,46,97,114,120,105,118,46,111,114,103,47,97,112,105,47,113,117,101,114,121,63,115,101,97,114,99,104,95,113,117,101,114,121,61,99,97,116,58])
ATOM = u([104,116,116,112,58,47,47,119,119,119,46,119,51,46,111,114,103,47,50,48,48,53,47,65,116,111,109])
EPMC = u([104,116,116,112,115,58,47,47,119,119,119,46,101,98,105,46,97,99,46,117,107,47,101,117,114,111,112,101,112,109,99,47,119,101,98,115,101,114,118,105,99,101,115,47,114,101,115,116,47,115,101,97,114,99,104,63,113,117,101,114,121,61])
OALEX = u([104,116,116,112,115,58,47,47,97,112,105,46,111,112,101,110,97,108,101,120,46,111,114,103,47,119,111,114,107,115,63,115,101,97,114,99,104,61])
CREF = u([104,116,116,112,115,58,47,47,97,112,105,46,99,114,111,115,115,114,101,102,46,111,114,103,47,119,111,114,107,115,63,113,117,101,114,121,61])
SSCH = u([104,116,116,112,115,58,47,47,97,112,105,46,115,101,109,97,110,116,105,99,115,99,104,111,108,97,114,46,111,114,103,47,103,114,97,112,104,47,118,49,47,112,97,112,101,114,47,115,101,97,114,99,104,63,113,117,101,114,121,61])
NASA = u([104,116,116,112,115,58,47,47,110,116,114,115,46,110,97,115,97,46,103,111,118,47,97,112,105,47,99,105,116,97,116,105,111,110,115,47,115,101,97,114,99,104,63,113,61])
ARCH = u([104,116,116,112,115,58,47,47,97,114,99,104,105,118,101,46,111,114,103,47,97,100,118,97,110,99,101,100,115,101,97,114,99,104,46,112,104,112,63,113,61])
GBIF = u([104,116,116,112,115,58,47,47,97,112,105,46,103,98,105,102,46,111,114,103,47,118,49,47,115,112,101,99,105,101,115,47,115,101,97,114,99,104,63,113,61])
INAT = u([104,116,116,112,115,58,47,47,97,112,105,46,105,110,97,116,117,114,97,108,105,115,116,46,111,114,103,47,118,49,47,116,97,120,97,63,113,61])
WIKI = u([104,116,116,112,115,58,47,47,101,110,46,119,105,107,105,112,101,100,105,97,46,111,114,103,47,119,47,97,112,105,46,112,104,112,63,97,99,116,105,111,110,61,113,117,101,114,121,38,108,105,115,116,61,115,101,97,114,99,104,38,102,111,114,109,97,116,61,106,115,111,110,38,115,114,115,101,97,114,99,104,61])

ALL_SOURCES = [
    ("arxiv", "cond-mat.mtrl-sci", "arXiv: Smart Materials & Metamaterials"),
    ("arxiv", "physics.app-ph", "arXiv: Applied Physics & Energy Harvesting"),
    ("arxiv", "cs.RO", "arXiv: Soft Robotics & Swarm Drones"),
    ("arxiv", "q-bio.NC", "arXiv: Spiking Neural Networks & Cognition"),
    ("epmc", "microplastic degradation OR enzyme engineering OR PFAS", "PubMed: Eco-Biotech & Toxin Breakdown"),
    ("epmc", "brain computer interface OR EMG prosthetic OR bionic sensor", "PubMed: Neuro-Interfaces & Bionics"),
    ("oalex", "atmospheric water harvesting hydrogel thermoelectric", "OpenAlex: Clean Water & Off-Grid Energy"),
    ("cref", "solid state battery electrolyte catalyst membrane", "CrossRef: Chemical & Energy Engineering"),
    ("ssch", "biomimetic self-healing polymer metamaterial", "Semantic Scholar: Breakthrough Materials"),
    ("nasa", "life support water recovery thermal protection sensor", "NASA NTRS: Aerospace & Extreme Tech"),
    ("arch", "subject:(chemistry) AND mediatype:(texts) AND year:[1900 TO 1985]", "Internet Archive: Old Chemistry Monographs"),
    ("arch", "subject:(natural history) AND mediatype:(texts) AND year:[1850 TO 1960]", "Internet Archive: Field Naturalist Chronicles"),
    ("gbif", "extremophile", "GBIF Field Biology: Extremophile Organisms"),
    ("inat", "mimicry", "iNaturalist: Evolutionary Adaptations"),
    ("wiki", "ancient technology lost material Roman concrete Damascus steel", "Historical Chronicles: Ancient Materials"),
    ("wiki", "ethnobotany medicinal plant alkaloid traditional remedy", "Ethnobotany & Traditional Pharmacopeia"),
]

def grab(kind: str, q: str) -> list:
    out, eq, off = [], urllib.parse.quote(q), random.randint(0, 45)
    try:
        if kind == "arxiv":
            root = ET.fromstring(urllib.request.urlopen(f"{ARXIV}{eq}&start={off}&sortBy=submittedDate&sortOrder=descending&max_results=5", timeout=20).read())
            ns = {"a": ATOM}
            for e in root.findall("a:entry", ns):
                out.append({"title": " ".join(e.find("a:title", ns).text.split()), "summary": " ".join(e.find("a:summary", ns).text.split())[:500], "link": e.find("a:id", ns).text.strip()})
        elif kind == "epmc":
            for r in requests.get(f"{EPMC}{eq}&resultType=core&pageSize=5&format=json", timeout=20).json().get("resultList", {}).get("result", []):
                out.append({"title": r.get("title", ""), "summary": str(r.get("abstractText", ""))[:500], "link": f"https://europepmc.org{r.get('pmid','')}"})
        elif kind == "oalex":
            for w in requests.get(f"{OALEX}{eq}&per-page=5&page={random.randint(1,9)}&sort=publication_date:desc", timeout=20).json().get("results", []):
                out.append({"title": w.get("title", ""), "summary": f"Year {w.get('publication_year')}: {', '.join([c.get('display_name','') for c in w.get('concepts', [])[:5]])}", "link": w.get("doi") or w.get("id", "")})
        elif kind == "cref":
            for it in requests.get(f"{CREF}{eq}&rows=5&offset={off}&sort=published&order=desc", timeout=20).json().get("message", {}).get("items", []):
                t = it.get("title", [])
                out.append({"title": t[0] if t else "", "summary": f"Subject: {', '.join(it.get('subject', [])[:4])}", "link": it.get("URL", "")})
        elif kind == "ssch":
            for p in requests.get(f"{SSCH}{eq}&offset={off}&limit=5&fields=title,abstract,url", timeout=20).json().get("data", []):
                out.append({"title": p.get("title", ""), "summary": str(p.get("abstract", ""))[:500], "link": p.get("url", "")})
        elif kind == "nasa":
            for r in requests.get(f"{NASA}{eq}&page[size]=5&page[from]={off}", timeout=20).json().get("results", []):
                out.append({"title": r.get("title", ""), "summary": str(r.get("abstract", ""))[:500], "link": f"https://nasa.gov{r.get('id','')}"})
        elif kind == "arch":
            for d in requests.get(f"{ARCH}{eq}&fl[]=identifier,title,description,year&rows=5&page={random.randint(1,7)}&output=json", timeout=20).json().get("response", {}).get("docs", []):
                desc = " ".join(d["description"]) if isinstance(d.get("description"), list) else str(d.get("description", ""))
                out.append({"title": f"{d.get('title','')} ({d.get('year','')})", "summary": desc[:500], "link": f"https://archive.org{d.get('identifier','')}"})
        elif kind == "gbif":
            for s in requests.get(f"{GBIF}{eq}&offset={off}&limit=5", timeout=20).json().get("results", []):
                out.append({"title": f"{s.get('scientificName','')} ({s.get('vernacularName','wild')})", "summary": f"Habitat: {s.get('habitats')} | Kingdom: {s.get('kingdom')}", "link": f"https://gbif.org{s.get('key','')}"})
        elif kind == "inat":
            for t in requests.get(f"{INAT}{eq}&page={random.randint(1,6)}&per_page=5", timeout=20).json().get("results", []):
                out.append({"title": f"{t.get('name','')} ({t.get('preferred_common_name','')})", "summary": str(t.get("wikipedia_summary", ""))[:500], "link": t.get("wikipedia_url", "")})
        elif kind == "wiki":
            for p in requests.get(f"{WIKI}{eq}&sroffset={off}&srlimit=5", headers={"User-Agent": "FrankensteinLab/1.0"}, timeout=20).json().get("query", {}).get("search", []):
                out.append({"title": p.get("title", ""), "summary": re.sub(r"<[^>]+>", "", p.get("snippet", ""))[:500], "link": f"https://wikipedia.org{urllib.parse.quote(p.get('title','').replace(' ','_'))}"})
    except Exception:
        pass
    random.shuffle(out)
    return [x for x in out if x.get("title")]
