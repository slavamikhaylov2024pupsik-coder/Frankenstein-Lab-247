import os, re, json, time, random, subprocess, urllib.request, urllib.parse, xml.etree.ElementTree as ET
import requests

GH_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
TG_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ARXIV_API = "".join(map(chr, [104,116,116,112,58,47,47,101,120,112,111,114,116,46,97,114,120,105,118,46,111,114,103,47,97,112,105,47,113,117,101,114,121,63,115,101,97,114,99,104,95,113,117,101,114,121,61,99,97,116,58]))
ATOM_NS = "".join(map(chr, [104,116,116,112,58,47,47,119,119,119,46,119,51,46,111,114,103,47,50,48,48,53,47,65,116,111,109]))
EPMC_API = "".join(map(chr, [104,116,116,112,115,58,47,47,119,119,119,46,101,98,105,46,97,99,46,117,107,47,101,117,114,111,112,101,112,109,99,47,119,101,98,115,101,114,118,105,99,101,115,47,114,101,115,116,47,115,101,97,114,99,104,63,113,117,101,114,121,61]))
OPENALEX_API = "".join(map(chr, [104,116,116,112,115,58,47,47,97,112,105,46,111,112,101,110,97,108,101,120,46,111,114,103,47,119,111,114,107,115,63,115,101,97,114,99,104,61]))
ARCHIVE_API = "".join(map(chr, [104,116,116,112,115,58,47,47,97,114,99,104,105,118,101,46,111,114,103,47,97,100,118,97,110,99,101,100,115,101,97,114,99,104,46,112,104,112,63,113,61]))
GH_MODELS_URL = "".join(map(chr, [104,116,116,112,115,58,47,47,109,111,100,101,108,115,46,105,110,102,101,114,101,110,99,101,46,97,105,46,97,122,117,114,101,46,99,111,109,47,99,104,97,116,47,99,111,109,112,108,101,116,105,111,110,115]))
POLLINATIONS_URL = "".join(map(chr, [104,116,116,112,115,58,47,47,116,101,120,116,46,112,111,108,108,105,110,97,116,105,111,110,115,46,97,105,47,111,112,101,110,97,105]))
TG_BASE = "".join(map(chr, [104,116,116,112,115,58,47,47,97,112,105,46,116,101,108,101,103,114,97,109,46,111,114,103,47,98,111,116]))

SOURCES = [
    ("arxiv", "cond-mat.mtrl-sci", "Smart Materials & Metamaterials"),
    ("arxiv", "physics.app-ph", "Applied Physics & Energy Harvesting"),
    ("arxiv", "cs.RO", "Soft Robotics & Swarm Drones"),
    ("epmc", "microplastic degradation OR enzyme engineering OR PFAS remediation", "Eco-Biotech & Plastic/Toxin Breakdown"),
    ("epmc", "brain computer interface OR EMG prosthetic OR bionic sensor", "Neuro-Interfaces & Bionics"),
    ("openalex", "atmospheric water harvesting hydrogel thermoelectric", "Clean Water & Off-Grid Energy Tech"),
    ("archive", "subject:(chemistry) AND mediatype:(texts) AND year:[1920 TO 1985]", "Classic Industrial Chemistry Books"),
    ("archive", "subject:(engineering) AND mediatype:(texts) AND year:[1920 TO 1985]", "Classic Mechanical & Electrical Engineering"),
]

def fetch_source(kind: str, query: str) -> list:
    items = list()
    try:
        if kind == "arxiv":
            url = f"{ARXIV_API}{urllib.parse.quote(query)}&sortBy=submittedDate&sortOrder=descending&max_results=5"
            root = ET.fromstring(urllib.request.urlopen(url, timeout=20).read())
            ns = {"a": ATOM_NS}
            for e in root.findall("a:entry", ns):
                items.append({"title": " ".join(e.find("a:title", ns).text.split()), "summary": " ".join(e.find("a:summary", ns).text.split())[:550], "link": e.find("a:id", ns).text.strip()})
        elif kind == "epmc":
            data = requests.get(f"{EPMC_API}{urllib.parse.quote(query)}&resultType=core&pageSize=5&format=json", timeout=20).json()
            for r in data.get("resultList", dict()).get("result", list()):
                items.append({"title": r.get("title", ""), "summary": str(r.get("abstractText", ""))[:550], "link": f"https://europepmc.org{r.get('pmid', '')}"})
        elif kind == "openalex":
            data = requests.get(f"{OPENALEX_API}{urllib.parse.quote(query)}&per-page=5&sort=publication_date:desc", timeout=20).json()
            for w in data.get("results", list()):
                items.append({"title": w.get("title", ""), "summary": f"Year: {w.get('publication_year')} | Tags: {', '.join([c.get('display_name','') for c in w.get('concepts', list())[:5]])}", "link": w.get("doi") or w.get("id", "")})
        elif kind == "archive":
            data = requests.get(f"{ARCHIVE_API}{urllib.parse.quote(query)}&fl[]=identifier,title,description,year&rows=5&page=1&output=json", timeout=20).json()
            for d in data.get("response", dict()).get("docs", list()):
                desc = " ".join(d["description"]) if isinstance(d.get("description"), list) else str(d.get("description", ""))
                items.append({"title": f"{d.get('title', '')} ({d.get('year', 'classic')})", "summary": desc[:550], "link": f"https://archive.org{d.get('identifier', '')}"})
    except Exception as e:
        print(f"Fetch {kind} skip: {e}")
    return [x for x in items if x.get("title")]

def ask_free_ai(prompt: str, temp: float = 0.75) -> str:
    if GH_TOKEN:
        for model in ("Meta-Llama-3.3-70B-Instruct", "gpt-4o-mini"):
            try:
                r = requests.post(GH_MODELS_URL, headers={"Authorization": f"Bearer {GH_TOKEN}", "Content-Type": "application/json"}, json={"model": model, "messages": list((dict(role="user", content=prompt),)), "temperature": temp, "max_tokens": 2500}, timeout=50).json()
                choices = r.get("choices", list())
                if choices:
                    txt = choices.pop(0).get("message", dict()).get("content", "").strip()
                    if txt: return txt
            except Exception: continue
    try:
        r = requests.post(POLLINATIONS_URL, headers={"Content-Type": "application/json"}, json={"model": "openai", "messages": list((dict(role="user", content=prompt),)), "temperature": temp}, timeout=50).json()
        choices = r.get("choices", list())
        if choices: return choices.pop(0).get("message", dict()).get("content", "").strip()
    except Exception: pass
    return ""

def run_collision():
    src_a, src_b = random.sample(SOURCES, 2)
    print(f"Colliding [{src_a[2]}] x [{src_b[2]}]...")
    items_a, items_b = fetch_source(src_a[0], src_a[1]), fetch_source(src_b[0], src_b[1])
    if not items_a or not items_b: return

    report_ru = ask_free_ai(
        f"You are a radical hardware, materials & biotech inventor (NO abstract pure math!).\n"
        f"TECH A ({src_a[2]}):\n{json.dumps(items_a, indent=2, ensure_ascii=False)}\n\n"
        f"TECH B ({src_b[2]}):\n{json.dumps(items_b, indent=2, ensure_ascii=False)}\n\n"
        "Combine a real physical/chemical mechanism from A with B to invent a TANGIBLE, BUILDABLE device, smart material, or bio-protocol solving a global problem (clean water, energy, plastic/toxins, bionics, robotics).\n"
        "Write a crisp report in Russian (max 1900 chars) with:\n"
        "1. 🛠️ ПРОТОТИП / МАТЕРИАЛ: what it is and how it works physically\n"
        "2. 🌍 ГЛОБАЛЬНАЯ ВЫГОДА: exact real-world problem it crushes\n"
        "3. 🔧 КАК СОБРАТЬ / ПРОВЕРИТЬ: concrete physical parameters & components\n"
        "4. 🔗 ИСТОЧНИКИ: exact links"
    )
    if not report_ru: return

    raw_code = ask_free_ai(f"Write a short Python engineering simulation (ONLY stdlib, numpy, scipy) calculating real physical parameters (efficiency, power output, yield, or reaction rate) of this prototype and printing concrete numbers:\n\n{report_ru}\n\nOutput ONLY code inside ```python ... ```.", temp=0.2)
    m = re.search(r"```(?:python)?\s*([\s\S]*?)```", raw_code)
    sim_code = (m.group(1) if m else raw_code).strip()

    os.makedirs("experiments", exist_ok=True)
    sim_file = f"experiments/sim_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.py"
    with open(sim_file, "w", encoding="utf-8") as sf: sf.write(sim_code)

    sim_ok, sim_out = False, ""
    try:
        proc = subprocess.run(["python", sim_file], capture_output=True, text=True, timeout=30)
        sim_ok = (proc.returncode == 0 and len(proc.stdout.strip()) > 0)
        sim_out = (proc.stdout if sim_ok else proc.stderr).strip()[:1400]
    except Exception as e:
        sim_out = f"Error: {e}"

    judge_txt = ask_free_ai(f"Chief Hardware & Biotech Engineer referee. Score 1.0..10.0 (>= 8.5 ONLY if physically realistic, buildable, high global impact, and engineering simulation prints solid real-world numbers).\nINVENTION:\n{report_ru}\nSIM OK: {sim_ok}\nOUT:\n{sim_out}\nStart reply with `SCORE: X.X` + 2 Russian sentences.", temp=0.2)
    sm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judge_txt)
    score = float(sm.group(1)) if (sm and sim_ok) else (5.5 if sim_ok else 2.5)
    verdict_ru = judge_txt.strip() or "Расчёт не подтвердил параметры прототипа."

    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    entry_md = f"\n---\n### 🛠️ [{ts}] {src_a[2]} × {src_b[2]} | Score: **{score}/10**\n\n{report_ru}\n\n**⚖️ Инженерный аудит:** {verdict_ru}\n**📊 Расчёт параметров (`{sim_file}`):**\n```text\n{sim_out}\n```\n"
    if not os.path.exists("DISCOVERIES.md"):
        with open("DISCOVERIES.md", "w", encoding="utf-8") as f: f.write("# 🛠️ Frankenstein-Lab-247 — Tangible Hardware & Biotech Blueprints\n")
    with open("DISCOVERIES.md", "a", encoding="utf-8") as f: f.write(entry_md)

    if score >= 8.5 and TG_TOKEN and TG_CHAT_ID:
        alert = f"🚨 ПРОРЫВНОЙ ПРОТОТИП ({score}/10)\n🛠️ {src_a[2]} × {src_b[2]}\n\n{report_ru}\n\n⚖️ {verdict_ru}\n📊 РАСЧЁТ:\n{sim_out[:550]}\n📁 {sim_file}"
        requests.post(f"{TG_BASE}{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": alert[:4000]}, timeout=20)
    else:
        print(f"Archived silently ({score}/10).")

if __name__ == "__main__":
    run_collision()
