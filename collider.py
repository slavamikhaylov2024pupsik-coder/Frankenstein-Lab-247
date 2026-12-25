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

def ask_ai(prompt: str, temp: float = 0.7) -> str:
    if GH_TOKEN:
        for url in (GH_URL_1, GH_URL_2):
            for model in ("openai/gpt-4o-mini", "meta/Meta-Llama-3.3-70B-Instruct", "Meta-Llama-3.3-70B-Instruct", "gpt-4o-mini"):
                try:
                    r = requests.post(url, headers={"Authorization": f"Bearer {GH_TOKEN}", "Content-Type": "application/json"}, json={"model": model, "messages": list((dict(role="user", content=prompt),)), "temperature": temp, "max_tokens": 3000}, timeout=45).json()
                    ch = r.get("choices", list())
                    if ch:
                        txt = ch.pop(0).get("message", dict()).get("content", "").strip()
                        if txt:
                            print(f"AI OK: {model}", flush=True)
                            return txt
                except Exception:
                    continue
    for p_mod in ("openai", "llama", "mistral", "deepseek"):
        try:
            r = requests.post(POLLINATIONS, headers={"Content-Type": "application/json"}, json={"model": p_mod, "messages": list((dict(role="user", content=prompt),)), "temperature": temp}, timeout=55).json()
            ch = r.get("choices", list())
            if ch:
                txt = ch.pop(0).get("message", dict()).get("content", "").strip()
                if txt:
                    print(f"AI OK: Pollinations ({p_mod})", flush=True)
                    return txt
        except Exception as e:
            print(f"Pollinations {p_mod} skip: {e}", flush=True)
        time.sleep(3)
    return ""

def run_collision():
    for attempt in range(8):
        src_a, src_b = random.sample(sources.ALL_SOURCES, 2)
        print(f"Attempt {attempt+1}: [{src_a[2]}] x [{src_b[2]}]...", flush=True)
        items_a, items_b = sources.grab(src_a[0], src_a[1]), sources.grab(src_b[0], src_b[1])
        if items_a and items_b:
            print(f"Fetched {len(items_a)} + {len(items_b)} items!", flush=True)
            break
    else:
        print("All source attempts empty.", flush=True)
        return

    combo_prompt = (
        f"You are a radical hardware, materials, biomimicry & biotech inventor.\n"
        f"SOURCE A ({src_a[2]}):\n{json.dumps(items_a, indent=2, ensure_ascii=False)}\n\n"
        f"SOURCE B ({src_b[2]}):\n{json.dumps(items_b, indent=2, ensure_ascii=False)}\n\n"
        "Fuse a real mechanism, natural adaptation, or historical recipe from Source A with Source B to invent a TANGIBLE, BUILDABLE device, smart material, or bio-protocol solving a global problem.\n"
        "Output TWO exact sections using XML tags:\n"
        "<REPORT>\n"
        "Crisp report in Russian (max 1800 chars) with:\n"
        "1. 🛠️ ПРОТОТИП / МАТЕРИАЛ\n"
        "2. 🌍 ГЛОБАЛЬНАЯ ВЫГОДА\n"
        "3. 🔧 КАК СОБРАТЬ / ПРОВЕРИТЬ\n"
        "4. 🔗 ИСТОЧНИКИ (exact links)\n"
        "</REPORT>\n"
        "<CODE>\n"
        "Self-contained Python script (ONLY stdlib, numpy, scipy) that quantitatively simulates the physical/chemical performance of this prototype and prints concrete numbers. NO markdown backticks inside <CODE>.\n"
        "</CODE>"
    )
    raw = ask_ai(combo_prompt, temp=0.7)
    if not raw:
        print("Empty AI response after all fallbacks.", flush=True)
        return

    rep_m = re.search(r"<REPORT>([\s\(\S\)]*?)</REPORT>", raw)
    code_m = re.search(r"<CODE>([\s\(\S\)]*?)</CODE>", raw)
    report_ru = (rep_m.group(1) if rep_m else raw.split("<CODE>")[0]).strip()
    sim_code = (code_m.group(1) if code_m else "").strip()
    sim_code = re.sub(r"^```[a-zA-Z]*\s*|\s*```\$", "", sim_code).strip()

    sim_file = "none"
    sim_ok, sim_out = False, "Код симуляции не сгенерирован"
    if len(sim_code) > 30:
        os.makedirs("experiments", exist_ok=True)
        sim_file = f"experiments/sim_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.py"
        with open(sim_file, "w", encoding="utf-8") as sf:
            sf.write(sim_code)
        try:
            proc = subprocess.run(["python", sim_file], capture_output=True, text=True, timeout=30)
            sim_ok = (proc.returncode == 0 and len(proc.stdout.strip()) > 0)
            sim_out = (proc.stdout if sim_ok else proc.stderr).strip()[:1400]
        except Exception as e:
            sim_out = f"Error: {e}"

    time.sleep(4)
    judge_txt = ask_ai(f"Chief Hardware & Biotech Engineer referee. Score 1.0..10.0 (>= 8.5 ONLY if physically realistic, buildable, high global impact, and simulation prints solid numbers).\nINVENTION:\n{report_ru}\nSIM OK: {sim_ok}\nOUT:\n{sim_out}\nStart reply with `SCORE: X.X` + 2 Russian sentences.", temp=0.2)
    sm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", judge_txt)
    score = float(sm.group(1)) if (sm and sim_ok) else (5.5 if sim_ok else 3.0)
    verdict_ru = judge_txt.strip() or "Расчёт не подтвердил параметры прототипа."

    ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
    entry_md = f"\n---\n### 🛠️ [{ts}] {src_a[2]} × {src_b[2]} | Score: **{score}/10**\n\n{report_ru}\n\n**⚖️ Инженерный аудит:** {verdict_ru}\n**📊 Расчёт (`{sim_file}`):**\n```text\n{sim_out}\n```\n"
    if not os.path.exists("DISCOVERIES.md"):
        with open("DISCOVERIES.md", "w", encoding="utf-8") as f:
            f.write("# 🛠️ Frankenstein-Lab-247 — 10-Archive Hardware & Biomimicry Blueprints\n")
    with open("DISCOVERIES.md", "a", encoding="utf-8") as f:
        f.write(entry_md)
    print(f"Saved to DISCOVERIES.md ({score}/10)", flush=True)

    if score >= 8.5 and TG_TOKEN and TG_CHAT_ID:
        alert = f"🚨 ПРОРЫВНОЙ ПРОТОТИП ({score}/10)\n🛠️ {src_a[2]} × {src_b[2]}\n\n{report_ru}\n\n⚖️ {verdict_ru}\n📊 РАСЧЁТ:\n{sim_out[:550]}\n📁 {sim_file}"
        requests.post(f"{TG_BASE}{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": alert[:4000]}, timeout=20)
        print("🚨 BREAKTHROUGH ALERT SENT!", flush=True)

if __name__ == "__main__":
    run_collision()
