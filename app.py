import os
import time
import json
import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Streamlit Sidkonfiguration
st.set_page_config(
    page_title="AI QA Audio Evaluator | Moln vs Lokal Pipeline",
    layout="wide",
    page_icon="🎙️"
)

# Header & Titel
st.title("🎙️ AI Kundtjänstanalys: Moln vs Lokal Pipeline")
st.markdown("""
Jämför två arkitekturer för automatisk kvalitetsgranskning (QA) av svenska kundtjänstsamtal:
1. **Molnbaserad Multimodal LLM**: Google Gemini 1.5 Flash (Direkt ljudbearbetning via API).
2. **Lokal Speech-to-Text + LLM Pipeline**: OpenAI Whisper (Tal-till-text) + Vstorm GPT-SW3 Instruct (Öppen svensk modell).
""")

# --- Sidebar: Konfiguration & API-nycklar ---
st.sidebar.header("⚙️ Konfiguration & Inställningar")

# 1. Gemini API-nyckel
env_gemini_key = os.getenv("GEMINI_API_KEY", "")
gemini_api_key = st.sidebar.text_input(
    "Google Gemini API-nyckel",
    value=env_gemini_key,
    type="password",
    help="Skriv in din API-nyckel från Google AI Studio"
)

# 2. Val av lokal LLM (Endast helt öppna modeller utan inloggning)
DEFAULT_MODEL = "Vstorm/gpt-sw3-1.3b-instruct"

MODEL_MAP = {
    "Vstorm/gpt-sw3-1.3b-instruct (Öppen Svensk LLM)": "Vstorm/gpt-sw3-1.3b-instruct",
    "Qwen/Qwen2.5-1.5B-Instruct (Öppen Flerspråkig LLM)": "Qwen/Qwen2.5-1.5B-Instruct"
}

selected_label = st.sidebar.selectbox(
    "Välj lokal LLM-modell:",
    list(MODEL_MAP.keys()),
    index=0,
    key="local_model_select_v2",
    help="Alla modeller i listan är helt öppna och kräver ingen inloggning eller token."
)
model_choice = MODEL_MAP.get(selected_label, DEFAULT_MODEL)

st.sidebar.markdown("---")
st.sidebar.info("""
💻 **Hårdvarustatus:**
- CUDA GPU: {}
""".format("Tillgänglig (4-bitars kvantisering)" if (
    os.system("nvidia-smi >nul 2>&1") == 0 or 
    (lambda: (import_torch := __import__('torch')) and import_torch.cuda.is_available())()
) else "Ej tillgänglig (Körs på CPU float32)"))

# --- Cachning av modeller med @st.cache_resource ---
@st.cache_resource(show_spinner="Laddar OpenAI Whisper-modell...")
def load_whisper():
    import torch
    import whisper
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return whisper.load_model("base", device=device)

@st.cache_resource(show_spinner="Laddar öppen svensk LLM-modell...")
def load_open_sw3_model(model_name):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    
    # Om den gamla låsta sökvägen skickades av misstag, tvinga användning av Vstorm
    if "AI-Sweden-Models" in model_name or not model_name:
        model_name = "Vstorm/gpt-sw3-1.3b-instruct"
        
    device_available = torch.cuda.is_available()
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if device_available:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4"
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb_config,
                device_map="auto"
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                device_map={"": "cpu"}
            )
        return tokenizer, model
    except Exception:
        # Säkerhetsfallback till Vstorm om något nätverksfel eller behörighetsfel uppstår
        fallback_name = "Vstorm/gpt-sw3-1.3b-instruct"
        tokenizer = AutoTokenizer.from_pretrained(fallback_name)
        model = AutoModelForCausalLM.from_pretrained(fallback_name, torch_dtype=torch.float32, device_map={"": "cpu"})
        return tokenizer, model

# --- Inferensfunktioner ---
def run_gemini_pipeline(audio_path, prompt_text, api_key):
    import google.generativeai as genai
    
    if not api_key:
        raise ValueError("Saknar Gemini API-nyckel. Fyll i API-nyckeln i sidopanelen.")
        
    genai.configure(api_key=api_key)
    generation_config = {
        "temperature": 0.1,
        "response_mime_type": "application/json",
    }
    model = genai.GenerativeModel("gemini-1.5-flash", generation_config=generation_config)
    
    start_time = time.time()
    audio_file = genai.upload_file(path=audio_path)
    
    while audio_file.state.name == "PROCESSING":
        time.sleep(0.5)
        audio_file = genai.get_file(audio_file.name)
        
    response = model.generate_content([prompt_text, audio_file])
    
    try:
        genai.delete_file(audio_file.name)
    except Exception:
        pass
        
    latency = time.time() - start_time
    return response.text, latency

def run_local_pipeline(audio_path, prompt_text, whisper_model, sw3_tokenizer, sw3_model):
    import torch
    start_time = time.time()
    
    # Steg 1: Transkribering med Whisper (fp16 endast på GPU)
    use_fp16 = torch.cuda.is_available()
    whisper_res = whisper_model.transcribe(audio_path, language="sv", fp16=use_fp16)
    transcript = whisper_res.get("text", "").strip()
    
    # Steg 2: Bygg instruktionsprompt för GPT-SW3 Instruct
    formatted_prompt = f"<|sammanhang|>{prompt_text}\nTranskribering:\n{transcript}<|användare|>Utvärdera samtalet enligt reglerna och svara endast med JSON.<|assistent|>"
    
    inputs = sw3_tokenizer(formatted_prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
    # Steg 3: Inferens med GPT-SW3
    eos_id = sw3_tokenizer.eos_token_id if sw3_tokenizer.eos_token_id is not None else sw3_tokenizer.pad_token_id
    with torch.no_grad():
        outputs = sw3_model.generate(
            **inputs,
            max_new_tokens=350,
            temperature=0.1,
            do_sample=False,
            pad_token_id=eos_id
        )
        
    raw_output = sw3_tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    if "<|assistent|>" in raw_output:
        parsed_answer = raw_output.split("<|assistent|>")[-1].replace("<|slut|>", "").strip()
    else:
        parsed_answer = raw_output.strip()
        
    latency = time.time() - start_time
    return parsed_answer, latency, transcript

# --- Gränssnitt: Sektion 1 - Ljudval ---
st.subheader("1. Välj eller ladda upp ljudfil")
audio_source = st.radio("Välj källa för ljudfil:", ["Befintliga samtal i audio_files/", "Ladda upp egen fil (.mp3, .wav)"], horizontal=True)

selected_audio_path = None

if audio_source == "Befintliga samtal i audio_files/":
    audio_dir = "audio_files"
    files = [f for f in os.listdir(audio_dir) if f.endswith(('.mp3', '.wav', '.m4a'))] if os.path.exists(audio_dir) else []
    if files:
        choice = st.selectbox("Välj samtal från listan:", files)
        selected_audio_path = os.path.join(audio_dir, choice)
        st.audio(selected_audio_path)
    else:
        st.warning("Inga filer hittades i mappen `audio_files/`.")
else:
    uploaded = st.file_uploader("Ladda upp ljudfil:", type=["mp3", "wav", "m4a"])
    if uploaded is not None:
        os.makedirs("temp_uploads", exist_ok=True)
        temp_path = os.path.join("temp_uploads", uploaded.name)
        with open(temp_path, "wb") as f:
            f.write(uploaded.getbuffer())
        selected_audio_path = temp_path
        st.audio(selected_audio_path)

# --- Gränssnitt: Sektion 2 - QA Regler ---
st.subheader("2. QA Regler / System Prompt")
default_instruction = """Du är en expert på kvalitetsgranskning (QA) av svenska kundtjänstsamtal.
Utvärdera samtalet och identifiera regelbrott utifrån följande regler:
1. Otrevligt bemötande eller svordomar.
2. Brist på tålamod med kunden.
3. Glömmer bekräfta att kundens ärende är helt löst eller saknar GDPR-identifiering.

Returnera resultatet i strikt JSON-format:
{
  "overall_score": 85,
  "status": "Godkänd/Underkänd",
  "rule_violations": [
    {
      "rule": "Regelnamn",
      "quote": "Citat från samtalet",
      "severity": "High/Medium/Low"
    }
  ],
  "summary": "Kort sammanfattning av samtalet och förbättringsområden"
}"""

system_instruction = st.text_area("Anpassa systeminstruktion och QA-regler:", value=default_instruction, height=220)

# --- Gränssnitt: Sektion 3 - Körning & Resultat ---
st.subheader("3. Kör Jämförande Analys")

if st.button("🚀 Starta QA-utvärdering", type="primary", use_container_width=True):
    if not selected_audio_path or not os.path.exists(selected_audio_path):
        st.error("⚠️ Vänligen välj en giltig ljudfil innan du kör analysen.")
    else:
        col1, col2 = st.columns(2)
        
        # --- KOLUMN 1: Gemini 1.5 Flash (Moln) ---
        with col1:
            st.markdown("### ☁️ Google Gemini 1.5 Flash (Moln)")
            if not gemini_api_key:
                st.warning("🔑 Vänligen ange din Gemini API-nyckel i sidopanelen för att köra molntestet.")
            else:
                with st.spinner("Anropar Gemini API och analyserar ljudet..."):
                    try:
                        g_res, g_time = run_gemini_pipeline(selected_audio_path, system_instruction, gemini_api_key)
                        st.success(f"⏱️ Slutförd på **{g_time:.2f} sekunder**")
                        
                        st.markdown("**Strukturerad JSON-analys:**")
                        try:
                            parsed_g = json.loads(g_res)
                            st.json(parsed_g)
                        except Exception:
                            st.code(g_res, language="json")
                    except Exception as e:
                        st.error(f"❌ Fel vid anrop till Gemini: {e}")

        # --- KOLUMN 2: Lokal Pipeline (Whisper + GPT-SW3 Instruct) ---
        with col2:
            st.markdown(f"### 🖥️ Lokal Pipeline (Whisper + {model_choice.split('/')[-1]})")
            with st.spinner("Kör lokal Whisper-transkribering och GPT-SW3 inferens..."):
                try:
                    w_model = load_whisper()
                    sw3_tok, sw3_mod = load_open_sw3_model(model_choice)
                    
                    l_res, l_time, transcript = run_local_pipeline(
                        selected_audio_path, system_instruction, w_model, sw3_tok, sw3_mod
                    )
                    
                    st.success(f"⏱️ Slutförd på **{l_time:.2f} sekunder**")
                    
                    with st.expander("📜 Whisper Transkribering", expanded=True):
                        st.write(transcript if transcript else "(Ingen text kunde identifieras)")
                        
                    st.markdown("**GPT-SW3 Svar (JSON):**")
                    try:
                        parsed_l = json.loads(l_res)
                        st.json(parsed_l)
                    except Exception:
                        st.code(l_res, language="json")
                except Exception as e:
                    st.error(f"❌ Fel vid lokal körning: {e}")