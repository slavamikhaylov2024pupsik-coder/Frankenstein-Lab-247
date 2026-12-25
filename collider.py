import os, re, json, time, random, subprocess, requests
import sources

RAW_ENV = os.environ.get("MY_AI_KEY", "") + "\n" + os.environ.get("GOOGLE_KEYS", "")
ALL_TOKENS = list(dict.fromkeys([t.strip(" \"'") for t in re.split(r"[\s,;]+", RAW_ENV) if len(t.strip(" \"'")) > 20]))
GROQ_KEYS = [k for k in ALL_TOKENS if k.startswith("gsk_")]
GEM_KEYS = [k for k in ALL_TOKENS if not k.startswith("gsk_")]


TG_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

u = lambda c: "".join(map(chr, c))
GROQ_URL = u([104,116,116,112,115,58,47,47,97,112,105,46,103,114,111,113,46,99,111,109,47,111,112,101,110,97,105,47,118,49,47,99,104,97,116,47,99,111,109,112,108,101,116,105,111,110,115])
GEM_BASE = u([104,116,116,112,115,58,47,47,103,101,110,101,114,97,116,105,118,101,108,97,110,103,117,97,103,101,46,103,111,111,103,108,101,97,112,105,115,46,99,111,109,47,118,49,98,101,116,97,47,109,111,100,101,108,115,47])
TG_BASE = u([104,116,116,112,115,58,47,47,97,112,105,46,116,101,108,101,103,114,97,109,46,111,114,103,47,98,111,116])

GOOGLE_MODELS = (
    "gemma-4-31b-it",
    "gemma-4-26b-it",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
)

def strip_cjk(text: str) -> str:
    return re.sub(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+", "", text)

def ask_ai(prompt: str, temp: float = 0.65) -> str:
    random.shuffle(GROQ_KEYS)
    for k in GROQ_KEYS:
        try:
            resp = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"},
                json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": prompt}], "temperature": temp, "max_tokens": 3000},
                timeout=40
            )
            if resp.status_code == 200:
                ch = resp.json().get("choices", [])
                if ch:
                    txt = ch[0].get("message", {}).get("content", "").strip()
                    if txt:
                        print("   AI OK: Groq LPU", flush=True)
                        return strip_cjk(txt)
            else:
                print(f"   Groq HTTP {resp.status_code}: {resp.text[:70]}", flush=True)
        except Exception as e:
            print(f"   Groq err: {str(e)[:60]}", flush=True)

    random.shuffle(GEM_KEYS)
    for k in GEM_KEYS[:6]:
        for model in GOOGLE_MODELS:
            try:
                resp = requests.post(
                    f"{GEM_BASE}{model}:generateContent?key={k}",
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": temp}},
                    timeout=45
                )
                if resp.status_code == 200:
                    cands = resp.json().get("candidates", [])
                    if cands:
                        parts = cands[0].get("content", {}).get("parts", [])
                        if parts:
                            txt = parts[0].get("text", "").strip()
                            if txt:
                                print(f"   AI OK: {model}", flush=True)
                                return strip_cjk(txt)
                else:
                    print(f"   {model} HTTP {resp.status_code}", flush=True)
            except Exception:
                continue
    return ""

def extract_tag(text: str, tag: str) -> str:
    open_t, close_t = f"<{tag}>", f"</{tag}>"
    if open_t in text and close_t in text:
        return text.split(open_t, 1)[1].split(close_t, 1)[0].strip()
    return ""

def run_sim_3x_heal(sim_code: str, sim_file: str) -> tuple:
    err = "Empty code"
    for attempt in range(3):
        with open(sim_file, "w", encoding="utf-8") as sf:
            sf.write(sim_code)
        try:
            proc = subprocess.run(["python", sim_file], capture_output=True, text=True, timeout=25)
            if proc.returncode == 0 and len(proc.stdout.strip()) > 0:
                return True, proc.stdout.strip()[:1400]
            err = proc.stderr.strip()[:1000] or "Zero stdout"
        except Exception as e:
            err = str(e)
        if attempt < 2:
            print(f"   -> Self-healing sim (try {attempt+2}/3)...", flush=True)
            fix = ask_ai(
                f"Fix this Python 3 simulation error. Ensure valid syntax (no spaces in function names), safe indexing, realistic physical bounds (efficiency < 95%), and print concrete numbers.\n"
                f"ERROR:\n{err}\n\nCODE:\n{sim_code}\n\nOutput ONLY raw Python code without backticks.",
                temp=0.1
            )
            fix = fix.replace("```python", "").replace("```", "").strip()
            if len(fix) > 30:
                sim_code = fix
    return False, err

def single_collision(idx: int):
    for _ in range(6):
        src_a, src_b = random.sample(sources.ALL_SOURCES, 2)
        items_a, items_b = sources.grab(src_a[0], src_a[1]), sources.grab(src_b[0], src_b[1])
        if items_a and items_b: break
    else:
        return

    real_links = [str(x.get("link") or "") for x in (items_a[:2] + items_b[:2]) if str(x.get("link") or "").startswith("http")]
    links_md = "\n".join([f"- {lnk}" for lnk in real_links])

    print(f"[{idx}/5] Colliding [{src_a[2]}] x [{src_b[2]}]...", flush=True)
    combo_prompt = (
        f"You are a senior R&D materials, hardware & biotech engineer.\n"
        f"SOURCE A ({src_a[2]}):\n{json.dumps(items_a[:3], indent=2, ensure_ascii=False)}\n\n"
        f"SOURCE B ({src_b[2]}):\n{json.dumps(items_b[:3], indent=2, ensure_ascii=False)}\n\n"
        "Combine a real physical/chemical mechanism from A with B to design a TANGIBLE, BUILDABLE device, smart material, or bio-protocol.\n"
        "STRICT RULE: Write ONLY in clean Russian (English ONLY for chemical formulas). NO Chinese/Korean characters. NO invented URLs.\n"
        "Output TWO exact blocks:\n"
        "<REPORT>\n1. 🛠️ ПРОТОТИП / МАТЕРИАЛ\n2. 🌍 ГЛОБАЛЬНАЯ ВЫГОДА И ПРИМЕНЕНИЕ\n3. 🔧 КАК СОБРАТЬ / ПРОВЕРИТЬ\n</REPORT>\n"
        "<CODE>\nClean Python 3 script (ONLY stdlib, numpy, scipy) simulating realistic physical parameters (efficiency < 95%) and printing concrete numbers. NO backticks.\n</CODE>"
    )
    raw = ask_ai(combo_prompt, temp=0.65)
    if not raw:
        return

    report_ru = extract_tag(raw, "REPORT") or raw.split("<CODE>")[0].strip()
    sim_code = extract_tag(raw, "CODE").replace("```python", "").replace("```", "").strip()

    sim_file, sim_ok, sim_out = "none", False, "Код не сгенерирован"
    if len(sim_code) > 30:
        os.makedirs("experiments", exist_ok=True)
        sim_file = f"experiments/sim_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{idx}.py"
        sim_ok, sim_out = run_sim_3x_heal(sim_code, sim_file)

    judge_txt = ask_ai(
        "Strict Physics & Engineering Referee. Score 1.0..10.0. Give >= 7.0 ONLY if simulation executed with zero errors, obeys conservation laws (no 100% efficiency hallucinations), and models a realistic prototype.\n"
        f"INVENTION:\n{report_ru}\nSIM OK: {sim_ok}\nOUT:\n{sim_out}\n"
        "Write strictly in Russian. Start with `SCORE: X.X` + 2 crisp sentences.",
        temp=0.15
    )
    sm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judge_txt)
    score = float(sm.group(1)) if (sm and sim_ok) else (5.5 if sim_ok else 2.5)
    verdict_ru = judge_txt.strip() or "Симуляция не подтвердила параметры."

    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    card = (
        f"\n---\n### 🛠️ [{ts}] {src_a[2]} × {src_b[2]} | Score: **{score}/10**\n\n"
        f"{report_ru}\n\n**🔗 Проверенные источники API:**\n{links_md}\n\n"
        f"**⚖️ Инженерный аудит:** {verdict_ru}\n**📊 Расчёт (`{sim_file}`):**\n```text\n{sim_out}\n```\n"
    )

    with open("ARCHIVE_LOG.md", "a", encoding="utf-8") as af:
        af.write(card)

    if score >= 7.0 and sim_ok:
        if not os.path.exists("WINNERS.md"):
            with open("WINNERS.md", "w", encoding="utf-8") as wf:
                wf.write("# 🏆 Frankenstein-Lab-247 — Verified Gold Blueprints (Score >= 7.0/10)\n")
        with open("WINNERS.md", "a", encoding="utf-8") as wf:
            wf.write(card)
        print(f"   🏆 WINNER LOGGED TO WINNERS.md ({score}/10)!", flush=True)
    else:
        print(f"   -> Archived to ARCHIVE_LOG.md ({score}/10)", flush=True)

    if score >= 8.0 and sim_ok and TG_TOKEN and TG_CHAT_ID:
        alert = f"🏆 ПРОВЕРЕННЫЙ ПРОРЫВ ({score}/10)\n🛠️ {src_a[2]} × {src_b[2]}\n\n{report_ru}\n\n🔗 ИСТОЧНИКИ:\n{links_md}\n\n⚖️ {verdict_ru}\n📊 РАСЧЁТ:\n{sim_out[:550]}"
        requests.post(f"{TG_BASE}{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": alert[:4000]}, timeout=20)

if __name__ == "__main__":
    print(f"Loaded {len(GROQ_KEYS)} Groq keys + {len(GEM_KEYS)} Google keys.", flush=True)
    for i in range(1, 6):
        try:
            single_collision(i)
            time.sleep(2)
        except Exception as e:
            print(f"Batch {i} skip: {e}", flush=True)
