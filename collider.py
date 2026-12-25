import os, re, json, time, random, subprocess, urllib.request, xml.etree.ElementTree as ET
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
    papers = list()
    for entry in root.findall("a:entry", ns):
        title = " ".join(entry.find("a:title", ns).text.split())
        summary = " ".join(entry.find("a:summary", ns).text.split())[:650]
        link = entry.find("a:id", ns).text.strip()
        papers.append({"title": title, "summary": summary, "link": link})
    return papers

def ask_free_ai(prompt: str, temp: float = 0.7) -> str:
    if GH_TOKEN:
        for model in ("Meta-Llama-3.3-70B-Instruct", "gpt-4o-mini"):
            try:
                r = requests.post(
                    GH_MODELS_URL,
                    headers={"Authorization": f"Bearer {GH_TOKEN}", "Content-Type": "application/json"},
                    json={"model": model, "messages": list((dict(role="user", content=prompt),)), "temperature": temp, "max_tokens": 2500},
                    timeout=50
                ).json()
                choices = r.get("choices", list())
                if choices:
                    txt = choices.pop(0).get("message", dict()).get("content", "").strip()
                    if txt:
                        print(f"AI OK: {model}")
                        return txt
            except Exception as e:
                print(f"GH {model} err: {e}")
    try:
        r = requests.post(
            POLLINATIONS_URL,
            headers={"Content-Type": "application/json"},
            json={"model": "openai", "messages": list((dict(role="user", content=prompt),)), "temperature": temp},
            timeout=50
        ).json()
        choices = r.get("choices", list())
        if choices:
            txt = choices.pop(0).get("message", dict()).get("content", "").strip()
            if txt:
                print("AI OK: Pollinations")
                return txt
    except Exception as e:
        print(f"Pollinations err: {e}")
    return ""

def run_collision():
    cat_a, cat_b, name_a, name_b = random.choice(PAIRS)
    print(f"Colliding {name_a} x {name_b}...")
    papers_a = fetch_arxiv(cat_a, 5)
    papers_b = fetch_arxiv(cat_b, 5)
    if not papers_a or not papers_b:
        print("Empty arXiv.")
        return

    # 1. Генерируем гипотезу чистым текстом
    report_ru = ask_free_ai(
        "You are Dr. Frankenstein of Cross-Domain Science.\n"
        f"DOMAIN A ({name_a}):\n{json.dumps(papers_a, indent=2)}\n\n"
        f"DOMAIN B ({name_b}):\n{json.dumps(papers_b, indent=2)}\n\n"
        "Find ONE non-obvious mathematical/physical isomorphism where a mechanism in Domain A solves a bottleneck in Domain B. "
        "Write a concise report in Russian (max 2000 chars) with exact arXiv links, concrete mechanism, and testable numerical prediction."
    )
    if not report_ru:
        print("No hypothesis generated.")
        return

    # 2. Генерируем чистый Python-скрипт симуляции In Silico
    raw_code = ask_free_ai(
        f"Write a short, self-contained Python script (using ONLY standard library, numpy, scipy) that numerically tests the core mathematical/physical prediction of this hypothesis and prints concrete numbers:\n\n{report_ru}\n\n"
        "Output ONLY valid Python code inside ```python ... ``` block. No explanations.",
        temp=0.2
    )
    m = re.search(r"```(?:python)?\s*([\s\S]*?)```", raw_code)
    sim_code = (m.group(1) if m else raw_code).strip()

    os.makedirs("experiments", exist_ok=True)
    ts_id = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    sim_file = f"experiments/sim_{ts_id}.py"
    with open(sim_file, "w", encoding="utf-8") as sf:
        sf.write(sim_code)

    sim_ok = False
    sim_out = ""
    try:
        proc = subprocess.run(["python", sim_file], capture_output=True, text=True, timeout=30)
        sim_ok = (proc.returncode == 0 and len(proc.stdout.strip()) > 0)
        sim_out = (proc.stdout if sim_ok else proc.stderr).strip()[:1500]
    except Exception as e:
        sim_out = f"Timeout/Error: {e}"

    print(f"Simulation OK={sim_ok} | Out: {sim_out[:120]}")

    # 3. Судья Фейнмана выставляет честный балл 1..10
    judge_txt = ask_free_ai(
        "You are Richard Feynman acting as a strict scientific referee. Score this hypothesis + simulation from 1.0 to 10.0. "
        "Give >= 8.5 ONLY if the simulation executed cleanly and numerically confirms a non-trivial physical/biological effect.\n"
        f"HYPOTHESIS:\n{report_ru}\n\nSIMULATION OK: {sim_ok}\nOUTPUT:\n{sim_out}\n\n"
        "Start your reply with `SCORE: X.X` followed by 2 sentences in Russian.",
        temp=0.2
    )
    sm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judge_txt)
    score = float(sm.group(1)) if (sm and sim_ok) else (5.5 if sim_ok else 2.5)
    verdict_ru = judge_txt.strip() or "Симуляция не подтвердила гипотезу."

    # 4. Всегда сохраняем лог в репозиторий
    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    entry_md = (
        f"\n---\n### ⚡ [{ts}] {name_a} × {name_b} | Score: **{score}/10**\n\n"
        f"{report_ru}\n\n"
        f"**⚖️ Судья Фейнмана:** {verdict_ru}\n"
        f"**📊 Симуляция (`{sim_file}`):**\n```text\n{sim_out}\n```\n"
    )
    if not os.path.exists("DISCOVERIES.md"):
        with open("DISCOVERIES.md", "w", encoding="utf-8") as f:
            f.write("# ⚡ Frankenstein-Lab-247 — Verified In-Silico Discoveries\n")
    with open("DISCOVERIES.md", "a", encoding="utf-8") as f:
        f.write(entry_md)

    # 5. В Telegram стучимся ТОЛЬКО при подтверждённом прорыве >= 8.5/10!
    if score >= 8.5 and TG_TOKEN and TG_CHAT_ID:
        alert = (
            f"🚨 ПРОРЫВ ПОДТВЕРЖДЁН ({score}/10) — {name_a} × {name_b}\n\n"
            f"{report_ru}\n\n"
            f"⚖️ {verdict_ru}\n"
            f"📊 ЦИФРЫ:\n{sim_out[:600]}\n\n"
            f"📁 Код: {sim_file}"
        )
        requests.post(f"{TG_BASE}{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": alert[:4000]}, timeout=20)
        print("🚨 BREAKTHROUGH ALERT SENT TO TELEGRAM!")
    else:
        print(f"Archived silently (score {score} < 8.5).")

if __name__ == "__main__":
    run_collision()
