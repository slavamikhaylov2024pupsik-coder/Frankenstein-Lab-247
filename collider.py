import os, re, ast, json, time, random, threading, subprocess, requests
from concurrent.futures import ThreadPoolExecutor
import sources

RAW_ENV = os.environ.get("MY_AI_KEY", "") + "\n" + os.environ.get("GOOGLE_KEYS", "")
ALL_TOKENS = list(dict.fromkeys([t.strip(" \"'") for t in re.split(r"[\s,;]+", RAW_ENV) if len(t.strip(" \"'")) > 20]))
GROQ_KEYS = [k for k in ALL_TOKENS if k.startswith("gsk_")]
GEM_KEYS = [k for k in ALL_TOKENS if not k.startswith("gsk_")]
TG_TOKEN, TG_CHAT_ID = os.environ.get("TG_BOT_TOKEN", "").strip(), os.environ.get("TG_CHAT_ID", "").strip()

u = lambda c: "".join(map(chr, c))
GROQ_URL = u([104,116,116,112,115,58,47,47,97,112,105,46,103,114,111,113,46,99,111,109,47,111,112,101,110,97,105,47,118,49,47,99,104,97,116,47,99,111,109,112,108,101,116,105,111,110,115])
GEM_BASE = u([104,116,116,112,115,58,47,47,103,101,110,101,114,97,116,105,118,101,108,97,110,103,117,97,103,101,46,103,111,111,103,108,101,97,112,105,115,46,99,111,109,47,118,49,98,101,116,97,47,109,111,100,101,108,115,47])
TG_BASE = u([104,116,116,112,115,58,47,47,97,112,105,46,116,101,108,101,103,114,97,109,46,111,114,103,47,98,111,116])
MODELS = ("gemma-4-31b-it", "gemma-4-26b-it", "gemini-3.1-flash-lite-preview", "gemini-3.5-flash-lite", "gemini-3-flash-preview")

LENSES = [
    ("MULTIVERSE_ARBITRAGE", "Simulate 3 parallel universes; dump all bugs and entropy into Universe-Trash, keeping ONLY the pure core mechanism."),
    ("PARACONSISTENT_FUSION", "Design around a physical contradiction (A and non-A simultaneously: rigid & fluid, or powered by degradation) resolved into a stable cycle."),
    ("FRACTAL_TOPOLOGY_11D", "Model molecules, fields, and spiking nodes as an 11.5D non-Euclidean crystal, then project its minimal 3D engineering blueprint."),
    ("OMEGA_POINT_COLLAPSE", "Treat these 3 disparate domain fragments as ruins of a perfected end-of-time artifact; reverse-entropy reconstruct the exact mechanism."),
]

LOCK, GIT_LOCK = threading.Lock(), threading.Lock()
STATS = {"done": 0, "wins": 0, "sim_fail": 0, "phys_fail": 0, "push": time.time()}
ALLOWED_LIBS = {"numpy", "scipy", "rdkit", "brian2", "sympy", "networkx"}

def strip_cjk(t: str) -> str:
    return re.sub(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+", "", t)

def live_push():
    with GIT_LOCK:
        if time.time() - STATS["push"] < 180: return
        STATS["push"] = time.time()
        try:
            mail = u([98,111,116,64,117,115,101,114,115,46,110,111,114,101,112,108,121,46,103,105,116,104,117,98,46,99,111,109])
            cmd = f'git config user.name "Frankenstein-Bot" && git config user.email "{mail}" && git add -A && (git diff --cached --quiet || git commit -m "OMEGA-Sim v2 batch") && git pull --rebase && git push'
            subprocess.run(cmd, shell=True, timeout=30)
            print("   LIVE PUSH COMPLETE!", flush=True)
        except Exception: pass

def ask_ai(prompt: str, temp: float = 0.85) -> str:
    if GEM_KEYS:
        for k in random.sample(GEM_KEYS, min(6, len(GEM_KEYS))):
            for m in MODELS:
                try:
                    r = requests.post(f"{GEM_BASE}{m}:generateContent?key={k}", json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": temp}}, timeout=35)
                    if r.status_code == 200:
                        parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                        if parts and parts[0].get("text", "").strip(): return strip_cjk(parts[0]["text"].strip())
                except Exception: continue
    if GROQ_KEYS:
        k = random.choice(GROQ_KEYS)
        for m in ("llama-3.1-8b-instant", "qwen-qwq-32b"):
            try:
                r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {k}", "Content-Type": "application/json"}, json={"model": m, "messages": [{"role": "user", "content": prompt}], "temperature": temp, "max_tokens": 3000}, timeout=30)
                if r.status_code == 200:
                    txt = r.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                    if txt: return strip_cjk(txt)
            except Exception: continue
    return ""

def tag(text: str, name: str) -> str:
    o, c = f"<{name}>", f"</{name}>"
    return text.split(o, 1)[1].split(c, 1)[0].strip() if (o in text and c in text) else ""

def clean_code(raw_c: str) -> str:
    return re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw_c.strip()).strip()
def audit_code(code: str) -> tuple:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"

    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])

    if not (imports & ALLOWED_LIBS):
        return False, f"Missing scientific library import. Must use at least one of: {sorted(ALLOWED_LIBS)}"

    if re.search(r'print\s*\([^)]*["\'].*\b(STABLE|OPTIMAL|PASSED|100%)\b.*["\']', code, re.IGNORECASE):
        return False, "Hardcoded verdict string in print() (e.g. 'STABLE' or 'OPTIMAL') is forbidden. Compute real metrics."

    for m in re.finditer(r'\b(?:eff|efficiency|eta)\s*=\s*(0?\.\d+|1(?:\.0+)?)', code, re.IGNORECASE):
        if float(m.group(1)) >= 0.95:
            return False, f"Unphysical efficiency constant ({m.group(1)} >= 0.95) violates thermodynamic limits."

    return True, "OK"

def audit_output(out_s: str) -> tuple:
    lines = [ln.strip() for ln in out_s.splitlines() if ln.strip()]
    if len(lines) < 6:
        return False, f"Output too short ({len(lines)} lines). Must print >= 6 rows with time/parameter sweep."

    table_rows = [ln for ln in lines if len(re.findall(r"[-+]?\d*\.\d+|\d+", ln)) >= 2]
    if len(table_rows) < 4:
        return False, f"Insufficient tabular data ({len(table_rows)} multi-number rows). Print a >= 4-row numerical table."

    for m in re.finditer(r'(\d+(?:\.\d+)?)\s*%', out_s):
        val = float(m.group(1))
        if 95.0 <= val <= 100.0:
            return False, f"Thermodynamic violation in stdout: efficiency/yield {val}% >= 95% threshold."

    e_in_vals = [float(x) for x in re.findall(r'(?:input\s*energy|energy\s*input|e_in)\s*[:=]\s*(\d+(?:\.\d+)?)', out_s, re.IGNORECASE)]
    e_out_vals = [float(x) for x in re.findall(r'(?:output\s*energy|energy\s*output|energy\s*consumed|total\s*energy|e_out)\s*[:=]\s*(\d+(?:\.\d+)?)', out_s, re.IGNORECASE)]
    if e_in_vals and e_out_vals and max(e_out_vals) > min(e_in_vals) * 1.001:
        return False, f"Energy conservation violation: output/consumed energy ({max(e_out_vals)}) exceeds input energy ({min(e_in_vals)})."

    return True, "OK"

def run_sim(code: str, path: str) -> tuple:
    err = "Empty"
    for a in range(3):
        c_ok, c_msg = audit_code(code)
        if not c_ok:
            err = f"Static Audit Failed: {c_msg}"
        else:
            with open(path, "w", encoding="utf-8") as f: f.write(code)
            try:
                p = subprocess.run(["python", path], capture_output=True, text=True, timeout=25)
                out_s = p.stdout.strip()
                if p.returncode == 0:
                    o_ok, o_msg = audit_output(out_s)
                    if o_ok:
                        return True, out_s[:1500]
                    err = f"Physics/Output Audit Failed: {o_msg}\nSTDOUT:\n{out_s[:400]}"
                else:
                    err = p.stderr.strip()[:900] or "Non-zero exit code"
            except Exception as e:
                err = f"Execution Timeout/Error: {e}"

        if a < 2:
            fix = clean_code(ask_ai(
                f"Fix Python 3 scientific simulation. Must import rdkit, brian2, scipy, numpy, sympy, or networkx; obey energy conservation (E_out <= E_in); keep efficiency < 95%; NO hardcoded 'STABLE' strings; print >= 6 rows with >= 4 multi-number table rows. Raw Python ONLY:\nERROR:\n{err}\nCODE:\n{code}", 0.1
            ))
            if len(fix) > 30: code = fix
    return False, err
def worker(wid: int, end_t: float):
    while time.time() < end_t:
        try:
            s1, s2, s3 = random.sample(sources.ALL_SOURCES, 3)
            i1, i2, i3 = sources.grab(s1[0], s1[1]), sources.grab(s2[0], s2[1]), sources.grab(s3[0], s3[1])
            if not (i1 and i2 and i3): time.sleep(1); continue
            links = "\n".join([f"- {x['link']}" for x in (i1[:1] + i2[:1] + i3[:1]) if str(x.get("link") or "").startswith("http")])
            lname, linstr = random.choice(LENSES)

            raw = ask_ai(
                f"Audacious R&D Architect under Ontological Lens [{lname}]: {linstr}\nD1 ({s1[2]}): {json.dumps(i1[:2], ensure_ascii=False)}\nD2 ({s2[2]}): {json.dumps(i2[:2], ensure_ascii=False)}\nD3 ({s3[2]}): {json.dumps(i3[:2], ensure_ascii=False)}\n"
                "Translate insight into a TANGIBLE, BUILDABLE device, molecule, or spiking neural architecture obeying real physics. Clean Russian ONLY (English ONLY for formulas/SMILES). NO CJK. NO invented URLs.\n"
                f"<REPORT>\n1. ОНТОЛОГИЧЕСКИЙ СИНТЕЗ ({lname})\n2. ПРИКЛАДНОЙ ПРОРЫВ\n3. СБОРКА И ПРОВЕРКА\n</REPORT>\n"
                "<CODE>\nPython 3 script validating with real libraries (rdkit for molecules/SMILES, brian2 for spiking neurons, scipy/numpy/sympy/networkx for physics). Enforce energy conservation (E_out <= E_in), efficiency < 95%, no hardcoded status strings, and print >= 6 row numerical sweep table. Raw Python ONLY.\n</CODE>", 0.92
            )
            if not raw: time.sleep(2); continue
            rep = tag(raw, "REPORT") or raw.split("<CODE>")[0].strip()
            code = clean_code(tag(raw, "CODE"))
            if len(code) <= 30: continue

            os.makedirs("experiments", exist_ok=True)
            sfile = f"experiments/omega_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}_w{wid}_{random.randint(10,99)}.py"
            ok, out = run_sim(code, sfile)

            j_txt = ask_ai(f"Ruthless Nobel-level Physics Referee. Score 1.0..10.0 (>= 7.5 ONLY if zero errors, strict energy/mass conservation, real math/simulators, genuinely original moonshot).\nINVENTION:\n{rep}\nSIM OK: {ok}\nOUT:\n{out}\nRussian ONLY. Start with `SCORE: X.X` + 2 sentences.", 0.1)
            sm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", j_txt)
            sc = float(sm.group(1)) if (sm and ok) else (5.0 if ok else 2.0)

            if 7.2 <= sc < 8.8 and ok and time.time() < end_t - 25:
                evo = ask_ai(f"Upgrade prototype ({sc}/10) to perfection: eliminate bottlenecks, refine parameters. Keep >= 6 row table and strict conservation laws in <CODE>:\n{rep}\nCritique: {j_txt}\nOutput <REPORT>...</REPORT> and <CODE>...</CODE>.", 0.6)
                er, ec = tag(evo, "REPORT"), clean_code(tag(evo, "CODE"))
                if er and len(ec) > 30:
                    eok, eout = run_sim(ec, sfile)
                    if eok:
                        rep, out = er, eout
                        ej = ask_ai(f"Re-score 1.0..10.0:\n{rep}\nOUT:\n{out}\nStart with `SCORE: X.X` + 2 Russian sentences.", 0.1)
                        esm = re.search(r"SCORE:\s*(\d+(?:\.\d+)?)", ej)
                        if esm and float(esm.group(1)) > sc: sc, j_txt = float(esm.group(1)), ej

            ts = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime())
            card = f"\n---\n### [{ts}] [{lname}] {s1[2]} x {s2[2]} x {s3[2]} | Score: **{sc}/10**\n\n{rep}\n\n**Источники:**\n{links}\n\n**Аудит:** {j_txt.strip()}\n**Симуляция (`{sfile}`):**\n```text\n{out}\n```\n"
            with LOCK:
                STATS["done"] += 1
                if not ok:
                    if "Audit Failed" in out: STATS["phys_fail"] += 1
                    else: STATS["sim_fail"] += 1
                os.makedirs("logs", exist_ok=True)
                with open(f"logs/archive_{time.strftime('%Y-%m-%d', time.gmtime())}.md", "a", encoding="utf-8") as af: af.write(card)
                            
                if sc >= 7.5 and ok:
                    STATS["wins"] += 1
                    if not os.path.exists("WINNERS.md"):
                        with open("WINNERS.md", "w", encoding="utf-8") as wf: wf.write("# Frankenstein-Lab-247 - Ontological + Real-Simulator Breakthroughs (>= 7.5/10)\n")
                    with open("WINNERS.md", "a", encoding="utf-8") as wf: wf.write(card)
                print(f"[W{wid}] #{STATS['done']} [{lname}] -> {sc}/10 | Wins:{STATS['wins']} PhysFail:{STATS['phys_fail']} SimFail:{STATS['sim_fail']}", flush=True)

            if sc >= 8.5 and ok and TG_TOKEN and TG_CHAT_ID:
                msg = f"OMEGA ПРОРЫВ ({sc}/10) [{lname}]\n{s1[2]} x {s2[2]} x {s3[2]}\n\n{rep}\n\nИСТОЧНИКИ:\n{links}\n\n{j_txt.strip()}\nСИМУЛЯЦИЯ:\n{out[:500]}"
                requests.post(f"{TG_BASE}{TG_TOKEN}/sendMessage", data={"chat_id": TG_CHAT_ID, "text": msg[:4000]}, timeout=20)
            live_push()
        except Exception: time.sleep(1)

if __name__ == "__main__":
    print(f"OMEGA-ONTOLOGY v2.0 (PHYSICS GUARD ACTIVE): {len(GROQ_KEYS)} Groq + {len(GEM_KEYS)} Google | 6 threads", flush=True)
    end_t = time.time() + 19800
    with ThreadPoolExecutor(max_workers=6) as pool:
        for w in range(1, 7): pool.submit(worker, w, end_t)
    print(f"OMEGA v2.0 FINISHED: Total={STATS['done']}, Wins={STATS['wins']}, PhysFail={STATS['phys_fail']}, SimFail={STATS['sim_fail']}", flush=True)
