#!/usr/bin/env python3
"""
MedEase BD — Local Web App Backend
Flask server that talks to the GGUF model via llama-cpp-python
Run: python app.py --gguf medease-gemma-gguf/medease-gemma-q6k.gguf
"""

import argparse, json, os, sys, re, threading, time
from pathlib import Path
from flask import Flask, request, jsonify, render_template, Response, stream_with_context

# ── CLI ───────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--gguf",   default="medease-gemma-gguf/medease-gemma-q6k.gguf",
                    help="Path to GGUF model file")
parser.add_argument("--host",   default="127.0.0.1")
parser.add_argument("--port",   type=int, default=5000)
parser.add_argument("--gpu-layers", type=int, default=-1,
                    help="-1 = all layers on GPU, 0 = CPU only")
args = parser.parse_args()

app = Flask(__name__)

# ── Load model ────────────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  MedEase BD — Loading model...")
print(f"  GGUF: {args.gguf}")
print(f"{'='*55}\n")

llm = None
model_status = {"loaded": False, "error": None, "loading": True}

def load_model():
    global llm
    try:
        from llama_cpp import Llama
        llm = Llama(
            model_path   = args.gguf,
            n_ctx        = 4096,        # increased from 1024
            n_gpu_layers = args.gpu_layers,
            verbose      = False,
            n_threads    = 4,
        )
        model_status["loaded"]  = True
        model_status["loading"] = False
        print("✅ Model loaded — server ready!\n")
    except Exception as e:
        model_status["error"]   = str(e)
        model_status["loading"] = False
        print(f"❌ Model load error: {e}\n")

threading.Thread(target=load_model, daemon=True).start()

# ── System prompt ─────────────────────────────────────────────────────────────
SYSTEM = """You are MedEase BD, a helpful bilingual medicine assistant for Bangladesh.
Answer in the same language the user writes in (English, বাংলা, or Banglish).
For every query provide:
- Generic name of the medicine
- Available brand names in Bangladesh
- Cheapest/affordable alternatives with prices in ৳
- Dosage information if asked
- Side effects if asked
- Safety warnings if relevant
Keep answers clear, concise and helpful. Always remind users to consult a doctor for medical advice."""

def extract_price_rag(pkg):
    if not isinstance(pkg, str): return None
    import re as _re
    m = _re.search(r'৳\s*([\d.]+)', pkg)
    return float(m.group(1)) if m else None


def rag_lookup(query):
    """RAG: Fetch verified medicine facts from CSV and inject into prompt."""
    try:
        import pandas as pd
        from collections import defaultdict
        med_path = Path(__file__).parent / "MedData" / "medicine.csv"
        gen_path = Path(__file__).parent / "MedData" / "generic.csv"
        if not med_path.exists():
            return ""
        med = pd.read_csv(med_path)
        gen = pd.read_csv(gen_path)
        q   = query.lower()
        matches = pd.DataFrame()
        for term in [q] + [w for w in q.split() if len(w) >= 3]:
            bm = med['brand name'].str.lower().str.contains(term, na=False)
            gm = med['generic'].str.lower().str.contains(term, na=False)
            matches = med[bm | gm].head(15)
            if not matches.empty:
                break
        if matches.empty:
            return ""
        generic_brands = defaultdict(list)
        for _, row in matches.iterrows():
            price = extract_price_rag(str(row.get('package container', '')))
            generic_brands[str(row['generic']).strip()].append({
                'brand': str(row['brand name']).strip(),
                'manufacturer': str(row['manufacturer']).strip(),
                'strength': str(row['strength']).strip(),
                'dosage_form': str(row['dosage form']).strip(),
                'price': price,
            })
        parts = []
        for gname, brands in generic_brands.items():
            brands.sort(key=lambda x: (x['price'] is None, x['price'] or 9999))
            gen_row = gen[gen['generic name'].str.lower() == gname.lower()]
            drug_class = indication = ""
            if not gen_row.empty:
                drug_class = str(gen_row.iloc[0].get('drug class', '')).strip()
                indication = str(gen_row.iloc[0].get('indication', '')).strip()[:200]
            cheapest = brands[0]
            cheap_str = f"{cheapest['brand']} \u09F3{cheapest['price']:.2f}" if cheapest['price'] else cheapest['brand']
            brand_lines = []
            for b in brands[:8]:
                p = f"\u09F3{b['price']:.2f}" if b['price'] else "N/A"
                brand_lines.append(f"  - {b['brand']} | {b['dosage_form']} {b['strength']} | {b['manufacturer']} | {p}")
            parts.append(f"[{gname}]\nClass: {drug_class} | Used for: {indication}\nCheapest: {cheap_str}\nBrands:\n" + "\n".join(brand_lines))
        return "=== VERIFIED DATABASE FACTS ===\n\n" + "\n\n".join(parts)
    except Exception:
        return ""


def build_prompt(messages):
    sys_msgs  = [m for m in messages if m["role"] == "system"]
    chat_msgs = [m for m in messages if m["role"] != "system"]
    chat_msgs = chat_msgs[-4:]
    trimmed   = sys_msgs + chat_msgs
    prompt = ""
    for m in trimmed:
        role    = m["role"]
        content = m["content"][:1200]
        if role == "system":
            prompt += f"<start_of_turn>system\n{content}<end_of_turn>\n"
        elif role == "user":
            prompt += f"<start_of_turn>user\n{content}<end_of_turn>\n"
        elif role == "assistant":
            prompt += f"<start_of_turn>model\n{content}<end_of_turn>\n"
    prompt += "<start_of_turn>model\n"
    return prompt

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/status")
def status():
    return jsonify(model_status)

@app.route("/api/chat", methods=["POST"])
def chat():
    if not model_status["loaded"]:
        if model_status["error"]:
            return jsonify({"error": f"Model failed to load: {model_status['error']}"}), 500
        return jsonify({"error": "Model still loading, please wait..."}), 503

    data     = request.json
    messages = data.get("messages", [])
    stream   = data.get("stream", False)

    # RAG: look up real database facts for the latest user query
    rag_context = ""
    user_msgs = [m for m in messages if m["role"] == "user"]
    if user_msgs:
        rag_context = rag_lookup(user_msgs[-1]["content"])

    system_with_rag = SYSTEM
    if rag_context:
        system_with_rag = SYSTEM + "\n\nUse these VERIFIED FACTS to answer accurately:\n\n" + rag_context

    full_messages = [{"role": "system", "content": system_with_rag}] + messages
    prompt        = build_prompt(full_messages)

    if stream:
        def generate():
            try:
                for chunk in llm(
                    prompt,
                    max_tokens       = 400,
                    temperature      = 0.15,
                    repeat_penalty   = 1.1,
                    stop             = ["<end_of_turn>", "<start_of_turn>", "\n\n\n"],
                    stream           = True,
                ):
                    token = chunk["choices"][0]["text"]
                    yield f"data: {json.dumps({'token': token})}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as e:
                yield f"data: {json.dumps({'error': str(e)})}\n\n"

        return Response(stream_with_context(generate()),
                        mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache",
                                 "X-Accel-Buffering": "no"})
    else:
        try:
            out    = llm(prompt, max_tokens=400, temperature=0.15,
                         repeat_penalty=1.1,
                         stop=["<end_of_turn>","<start_of_turn>"])
            answer = out["choices"][0]["text"].strip()
            return jsonify({"answer": answer})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

@app.route("/api/search", methods=["POST"])
def search():
    """Fast medicine search directly from CSV — no LLM needed"""
    import pandas as pd
    from collections import defaultdict

    q = request.json.get("query", "").strip().lower()
    if not q or len(q) < 2:
        return jsonify({"results": []})

    try:
        med_path = Path(__file__).parent / "MedData" / "medicine.csv"
        gen_path = Path(__file__).parent / "MedData" / "generic.csv"
        if not med_path.exists():
            return jsonify({"results": [], "error": "MedData not found"})

        med = pd.read_csv(med_path)
        gen = pd.read_csv(gen_path)

        def extract_price(pkg):
            if not isinstance(pkg, str): return None
            m = re.search(r'৳\s*([\d.]+)', pkg)
            return float(m.group(1)) if m else None

        # Search brand names and generic names
        brand_mask   = med['brand name'].str.lower().str.contains(q, na=False)
        generic_mask = med['generic'].str.lower().str.contains(q, na=False)
        matches      = med[brand_mask | generic_mask].head(30)

        results = []
        seen_generics = defaultdict(list)

        for _, row in matches.iterrows():
            price = extract_price(str(row.get('package container', '')))
            seen_generics[str(row['generic']).strip()].append({
                'brand':        str(row['brand name']).strip(),
                'generic':      str(row['generic']).strip(),
                'manufacturer': str(row['manufacturer']).strip(),
                'strength':     str(row['strength']).strip(),
                'dosage_form':  str(row['dosage form']).strip(),
                'price':        price,
                'package':      str(row['package container']).strip(),
            })

        for generic_name, brands in seen_generics.items():
            brands.sort(key=lambda x: (x['price'] is None, x['price'] or 9999))
            # Get drug class & indication from generic table
            gen_row = gen[gen['generic name'].str.lower() == generic_name.lower()]
            drug_class = ''
            indication = ''
            if not gen_row.empty:
                drug_class = str(gen_row.iloc[0].get('drug class', '')).strip()
                indication = str(gen_row.iloc[0].get('indication', '')).strip()
            results.append({
                'generic':    generic_name,
                'drug_class': drug_class,
                'indication': indication,
                'brands':     brands[:10],
                'cheapest':   brands[0] if brands else None,
            })

        return jsonify({"results": results[:8]})
    except Exception as e:
        return jsonify({"results": [], "error": str(e)})


if __name__ == "__main__":
    print(f"🌐 Open your browser → http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
