import os, json, time, random, urllib.request, xml.etree.ElementTree as ET
import requests

GH_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
TG_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

PAIRS = [
    ("quant-ph", "q-bio.NC", "Quantum Physics & Photonics", "Neurobiology & Brain Circuits"),
    ("cond-mat.mtrl-sci", "q-bio.BM", "Topological Materials", "Biomolecules & Protein Folding"),
    ("physics.flu-dyn", "q-bio.TO", "Fluid Dynamics & Turbulence", "Tissues, Blood Flow & Aging"),
    ("math.AT", "q-bio.GN", "Algebraic Topology", "Genomics & Cellular Networks"),
    ("physics.optics", "q-bio.CB", "Nonlinear Optics", "Cell Behavior & Mitochondria"),
]

ARXIV_API = "".join(map(chr, [104,116,116,112,58,47,47,101,120,112,111,114,116,46,97,114,120,105,118,46,111,114,103,47,97,112,105,47,113,117,101,114,121,63,115,101,97,114,99,104,95,113,117,101,114,121,61,99,97,116,58]))
ATOM_NS = "".join(map(chr, [104,116,116,112,58,47,47,119,119,119,46,119,51,46,111,114,103,47,50,48,48,53,47,65,116,111,109]))
GH_MODELS_URL = "".join(map(chr, [104,116,116,112,115,58,47,47,109,111,100,101,108,115,46,105,110,102,101,114,101,110,99,101,46,97,105,46,97,122,117,114,101,46,99,111,109,47,99,104,97,116,47,99,111,109,112,108,101,116,105,111,110,115]))
POLLINATIONS_URL = "".join(map(chr, [104,116,116,112,115,58,47,47,116,101,120,116,46,112,111,108,108,105,110,97,116,105,111,110,115,46,97,105,47,111,112,101,110,97,105]))
TG_BASE = "".join(map(chr, [104,116,116,112,115,58,47,47,97,112,105,46,116,101,108,101,103,114,97,109,46,111,114,103,47,98,111,116]))

def fetch_arxiv(cat: str, limit: int = 5) -> list:
    url = f"{ARXIV_API}{cat}&sortBy=submittedDate&sortOrder=descending&max_results={limit}"
    req = urllib.request.urlopen(url, timeout=25)
    root = ET.fromstring(req.read())
    ns = {"a": ATOM_NS}
    papers = []
    for entry in root.findall("a:entry", ns):
        title = " ".join(entry.find("a:title", ns).text.split())
        summary = " ".join(entry.find("a:summary", ns).text.split())[:650]
        link = entry.find("a:id", ns).text.strip()
        papers.append({"title": title, "summary": summary, "link": link})
    return papers

def ask_free_ai(prompt: str) -> str:
    if GH_TOKEN:
        for model in ("Meta-Llama-3.3-70B-Instruct", "gpt-4o-mini", "DeepSeek-R1"):
            try:
                r = requests.post(
                    GH_MODELS_URL,
                    headers={"Authorization": f"Bearer {GH_TOKEN}", "Content-Type": "application/json"},
                    json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.75, "max_tokens": 2048},
                    timeout=45
                ).json()
                choices = r.get("choices", list())
                if choices:
                    txt = choices.pop(0).get("message", dict()).get("content", "").strip()
                    if txt:
                        print(f"Success with GitHub Models ({model})")
                        return txt
            except Exception as e:
                print(f"GH model {model} skip: {e}")

    try:
        r = requests.post(
            POLLINATIONS_URL,
            headers={"Content-Type": "application/json"},
            json={"model": "openai", "messages": [{"role": "user", "content": prompt}], "temperature": 0.75},
            timeout=50
        ).json()
        choices = r.get("choices", list())
        if choices:
            txt = choices.pop(0).get("message", dict()).get("content", "").strip()
            if txt:
                print("Success with Pollinations Free")
                return txt
    except Exception as e:
        print(f"Pollinations skip: {e}")

    return ""

def run_collision():
    cat_a, cat_b, name_a, name_b = random.choice(PAIRS)
    print(f"Colliding {name_a} x {name_b}...")
    papers_a = fetch_arxiv(cat_a, 5)
    papers_b = fetch_arxiv(cat_b, 5)
    if not papers_a or not papers_b:
        print("Empty arXiv response.")
        return

    prompt = (
        "You are Dr. Frankenstein of Cross-Domain Science (combining Richard Feynman's strict physical rigor with radical lateral thinking).\n"
        f"DOMAIN A ({name_a}):\n{json.dumps(papers_a, indent=2)}\n\n"
        f"DOMAIN B ({name_b}):\n{json.dumps(papers_b, indent=2)}\n\n"
        "TASK:\n"
        "1. Find ONE non-obvious mathematical or physical isomorphism where a mechanism/method from a paper in Domain A directly solves an unsolved bottleneck in a paper from Domain B.\n"
        "2. Ruthlessly filter out sci-fi fluff. Keep only a physically/biologically testable hypothesis.\n"
        "3. Output a sharp report in Russian (max 2500 chars) with:\n"
        "   - ⚡ СШИВКА ФРАНКЕНШТЕЙНА: [Paper A Title] x [Paper B Title]\n"
        "   - 🧬 ГИПОТЕЗА ПРОРЫВА: (concrete mechanism)\n"
        "   - 🔬 ПЛАН ПРОВЕРКИ IN SILICO / В ЛАБОРАТОРИИ: (how to test it)\n"
        "   - 🔗 ИСТОЧНИКИ ARXIV: (both exact arXiv links)"
    )

    discovery = ask_free_ai(prompt)
    if not discovery:
        print("No AI response this cycle.")
        return

    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    entry_md = f"\n---\n### ⚡ Experiment [{ts}] — {name_a} × {name_b}\n\n{discovery}\n"

    if not os.path.exists("DISCOVERIES.md"):
        with open("DISCOVERIES.md", "w", encoding="utf-8") as f:
            f.write("# ⚡ Frankenstein-Lab-247 — Autonomous Cross-Domain Discoveries\n")
    with open("DISCOVERIES.md", "a", encoding="utf-8") as f:
        f.write(entry_md)

    if TG_TOKEN and TG_CHAT_ID:
        requests.post(
            f"{TG_BASE}{TG_TOKEN}/sendMessage",
            data={"chat_id": TG_CHAT_ID, "text": f"⚡ FRANKENSTEIN LAB ({name_a} × {name_b}):\n\n{discovery}"[:4000]},
            timeout=20
        )
    print("Collision complete and logged!")

if __name__ == "__main__":
    run_collision()
