import os, re, json, time, random, subprocess, requests
import sources

GH_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
TG_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

u = lambda c: "".join(map(chr, c))
GH_URL_1 = u([104,116,116,112,115,58,47,47,109,111,100,101,108,115,46,103,105,116,104,117,98,46,97,105,47,105,110,102,101,114,101,110,99,101,47,99,104,97,116,47,99,111,109,112,108,101,116,105,111,110,115])
GH_URL_2 = u([104,116,116,112,115,58,47,47,109,111,100,101,108,115,46,105,110,102,101,114,101,110,99,101,46,97,105,46,97,122,117,114,101,46,99,111,109,47,99,104,97,116,47,99,111,109,112,108,101,116,105,111,110,115])
POLLINATIONS = u([104,116,116,112,115,58,47,47,116,101,120,116,46,112,111,108,108,105,110,97,116,105,111,110,115,46,97,105,47,111,112,101,110,97,105])
TG_BASE = u([104,116,116,112,115,58,47,47,97,112,105,46,116,101,108,101,103,114,97,109,46,111,114,103,47,98,111,116])

def strip_cjk(text: str) -> str:
    return re.sub(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+", "", text)

def ask_ai(prompt: str, temp: float = 0.65) -> str:
    if GH_TOKEN:
        for url in (GH_URL_1, GH_URL_2):
            for model in ("openai/gpt-4o-mini", "gpt-4o-mini", "meta/Meta-Llama-3.3-70B-Instruct", "Meta-Llama-3.3-70B-Instruct"):
                try:
                    r = requests.post(url, headers={"Authorization": f"Bearer {GH_TOKEN}", "Content-Type": "application/json"}, json={"model": model, "messages": list((dict(role="user", content=prompt),)), "temperature": temp, "max_tokens": 3000}, timeout=45).json()
                    ch = r.get("choices", list())
                    if ch:
                        txt = ch.pop(0).get("message", dict()).get("content", "").strip()
                        if txt: return strip_cjk(txt)
                except Exception: continue
    for p_mod in ("openai", "mistral"):
        try:
            r = requests.post(POLLINATIONS, headers={"Content-Type": "application/json"}, json={"model": p_mod, "messages": list((dict(role="user", content=prompt),)), "temperature": temp}, timeout=50).json()
            ch = r.get("choices", list())
            if ch:
                txt = ch.pop(0).get("message", dict()).get("content", "").strip()
                if txt: return strip_cjk(txt)
        except Exception: pass
        time.sleep(2)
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
                f"Fix this Python 3 simulation error. Ensure valid Python syntax (no spaces in function names), safe array indexing, realistic physical bounds (efficiency < 100%), and print concrete numerical metrics.\n"
                f"ERROR:\n{err}\n\nBROKEN CODE:\n{sim_code}\n\nOutput ONLY valid raw Python code without markdown backticks.",
                temp=0.1
            )
            fix = re.sub(r"^```[a-zA-Z]*\s*|\s*```\$", "", fix).strip()
            if len(fix) > 30:
                sim_code = fix
    return False, err

def single_collision(idx: int):
    for _ in range(6):
        src_a, src_b = random.sample(sources.ALL_SOURCES, 2)
        items_a, items_b = sources.grab(src_a[0], src_a[1]), sources.grab(src_b[0], src_b[1])
        if items_a and items_b: break
    else: return

    real_links = [x["link"] for x in (items_a[:2] + items_b[:2]) if x.get("link", "").startswith("http")]
    links_md = "\n".join([f"- {lnk}" for lnk in real_links])

    print(f"[{idx}/4] Colliding [{src_a[2]}] x [{src_b[2]}]...", flush=True)
    combo_prompt = (
        f"You are a senior R&D materials & biotech engineer.\n"
        f"SOURCE A ({src_a[2]}):\n{json.dumps(items_a[:3], indent=2, ensure_ascii=False)}\n\n"
        f"SOURCE B ({src_b[2]}):\n{json.dumps(items_b[:3], indent=2, ensure_ascii=False)}\n\n"
        "Combine a real physical/chemical mechanism from A with B to design a TANGIBLE, BUILDABLE device, smart material, or bio-protocol.\n"
        "STRICT LANGUAGE RULE: Write ONLY in clean Russian (English allowed ONLY for standard chemical formulas or scientific acronyms). NEVER use Chinese, Korean, or Japanese characters. Do NOT invent URLs.\n"
        "Output TWO exact XML blocks:\n"
        "<REPORT>\n1. 🛠️ ПРОТОТИП / МАТЕРИАЛ\n2. 🌍 ГЛОБАЛЬНАЯ ВЫГОДА И ПРИМЕНЕНИЕ\n3. 🔧 КАК СОБРАТЬ / ПРОВЕРИТЬ\n</REPORT>\n"
        "<CODE>\nClean Python 3 script (ONLY stdlib, numpy, scipy) simulating realistic physical parameters (efficiency strictly < 95%, conserved energy) and printing concrete numbers. NO markdown backticks.\n</CODE>"
    )
    raw = ask_ai(combo_prompt, temp=0.65)
    if not raw: return

    rep_m = re.search(r"<REPORT>([\s\(\S\)]*?)</REPORT>", raw)
    code_m = re.search(r"<CODE>([\s\(\S\)]*?)</CODE>", raw)
    report_ru = strip_cjk((rep_m.group(1) if rep_m else raw.split("<CODE>")[0]).strip())
    sim_code = re.sub(r"^```[a-zA-Z]*\s*|\s*```\$", "", (code_m.group(1) if code_m else "")).strip()

    sim_file, sim_ok, sim_out = "none", False, "Код не сгенерирован"
    if len(sim_code) > 30:
        os.makedirs("experiments", exist_ok=True)
        sim_file = f"experiments/sim_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_{idx}.py"
        sim_ok, sim_out = run_sim_3x_heal(sim_code, sim_file)

    time.sleep(2)
    judge_txt = ask_ai(
        "Strict Physics & Engineering Referee. Score 1.0..10.0. Give >= 7.0 ONLY if simulation executed with zero errors, obeys conservation laws (no 100% efficiency hallucinations), and models a realistic buildable prototype.\n"
        f"INVENTION:\n{report_ru}\nSIM OK: {sim_ok}\nOUT:\n{sim_out}\n"
        "Write strictly in Russian. Start with `SCORE: X.X` + 2 crisp sentences.",
        temp=0.15
    )
    sm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judge_txt)
    score = float(sm.group(1)) if (sm and sim_ok) else (5.5 if sim_ok else 2.5)
    verdict_ru = strip_cjk(judge_txt.strip()) or "Симуляция не подтвердила параметры."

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
        alert = f"🏆 ПРОВЕРЕННЫЙ ПРОРЫВ ({score}/10)\n🛠️ {src_a[2]} × {src_b[2]}\n\n{report_ru}\n\n🔗 ИСТОЧНИКИ:\n{links_md}\n\n⚖️ {verdict_ru}\n📊 РАСЧЁТ:\n{sim_out[:500]}"
        requests.post(f"{TG_BASE}{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": alert[:4000]}, timeout=20)

if __name__ == "__main__":
    for i in range(1, 5):
        try:
            single_collision(i)
            time.sleep(3)
        except Exception as e:
            print(f"Batch {i} skip: {e}", flush=True)
