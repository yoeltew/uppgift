# 🚀 Inlämning: Assignment 4 - An Exploratory ML Project

**Kanal:** `#assignment_4`  
**Projekt:** QA Audio Evaluator (Kvalitetsgranskning av Svenska Kundtjänstsamtal)  
**Författare:** Student / AI Engineer  

---

### 📌 1. Ämne och motivering (Topic and Motivation)
Att granska och kvalitetssäkra kundtjänstsamtal manuellt kräver enorma resurser. I detta projekt utforskar och jämför jag två helt olika AI-arkitekturer för automatisk QA-analys och regelkontroll på svenska samtal:
1. **Molnbaserad Multimodal LLM (Google Gemini 1.5 Flash)** – Bearbetar ljudet direkt utan transkriberingssteg.
2. **Lokal Integritetssäker Pipeline (OpenAI Whisper + AI Sweden GPT-SW3)** – Transkriberar först ljudet och kör därefter lokal inferens med 4-bitars kvantisering.

Syftet är att utvärdera om en lokal open-source-pipeline på svenska kan konkurrera med molnmodeller gällande latens, strukturerad JSON-precision och hantering av integritetskänslig data.

---

### 📚 2. Huvudkällor & Dokumentation (Main Resources)
- **Google Gemini API Audio Docs**: [Gemini Audio Understanding Guide](https://ai.google.dev/gemini-api/docs/audio)
- **AI Sweden GPT-SW3**: [Hugging Face AI-Sweden-Models/gpt-sw3-1.3b](https://huggingface.co/AI-Sweden-Models/gpt-sw3-1.3b)
- **OpenAI Whisper**: [GitHub OpenAI Whisper Repo](https://github.com/openai/whisper)
- **BitsAndBytes Quantization**: [Hugging Face 4-bit Quantization Docs](https://huggingface.co/docs/transformers/main/en/main_classes/quantization)

---

### 🔗 3. Projektlänkar (Project Links)
- **GitHub Repository**: `https://github.com/user/qa-audio-evaluator`
- **Hugging Face Model Hub**: `https://huggingface.co/AI-Sweden-Models/gpt-sw3-1.3b`
- **Docker Image**: Byggs enkelt lokalt via `docker-compose up --build`

---

### ✅ 4. Vad som fungerade bäst (What Worked Best)
- **Gemini 1.5 Flash Multimodal Audio**: Imponerande snabb (latency ~3 sekunder) och exceptionell på att tolka tonläge, svordomar och regelbrott direkt ur ljudströmmen.
- **Whisper på svenska**: OpenAI Whisper ("base"-modellen) fungerar extremt väl på svenska kundtjänstsamtal och fångar specialtermer med hög noggrannhet.
- **BitsAndBytes 4-bitars kvantisering**: Gjorde det möjligt att köra GPT-SW3 på konsument-GPU:er med låg VRAM-förbrukning utan märkbar förlust i JSON-formatering.

---

### ⚠️ 5. Begränsningar och utmaningar (What Did Not Work / Challenges)
- **CPU-prestanda för den lokala pipelinen**: Om systemet körs på enbart CPU utan CUDA GPU blir GPT-SW3 inferensen betydligt långsammare (upp till 30-45 sekunder per samtal).
- **Strikt JSON-format med mindre lokala LLM:er**: Mindre modeller (1.3B) kräver mycket tydlig systempromptering (`<|sammanhang|>` / `<|assistent|>`) för att garantera giltig JSON utan extra fritext runt om.

---

### 💡 6. Lärdomar och reflektion (What You Learned)
- Multimodala molnmodeller minskar drastiskt komplexiteten i pipelines genom att eliminera separat STT (Speech-to-Text).
- För svenska språket ger AI Swedens specialtränade modeller (GPT-SW3) överlägsen förståelse för svensk grammatik och kontext jämfört med generella engelsk-centrerade småmodeller.
- Hybridlösningar (lokal Whisper + lokal LLM) är absolut nödvändiga när strikta krav på dataintegritet (GDPR / tystnadsplikt) förhindrar molnöverföring av ljud.

---

### 🎥 7. Disposition / Manus för Videogenomgång (Video Presentation Outline)

1. **Introduktion (0:00 - 0:45)**
   - Presentera problemställningen: Manuell QA-analys i kundtjänst vs. automatiserad AI-granskning.
   - Visa projektstrukturen i VS Code och Streamlit-gränssnittet.

2. **Demonstration av Molnpipeline (0:45 - 2:00)**
   - Välj `samtal1.mp3` i Streamlit-appen.
   - Kör Gemini 1.5 Flash-analysen. Visa svarstiden (~3s) och det genererade JSON-betygskortet med identifierade regelbrott.

3. **Demonstration av Lokal Pipeline (2:00 - 3:30)**
   - Visa hur Whisper transkriberar ljudfilen till svensk text.
   - Visa inferensen med GPT-SW3 (4-bit kvantiserad).
   - Jämför resultat och latens sida vid sida med Gemini.

4. **Kod- & Arkitekturgenomgång (3:30 - 4:30)**
   - Gå igenom `app.py` och cachingmekanismerna (`@st.cache_resource`).
   - Visa `Dockerfile` och `docker-compose.yml` med volymmontering av Hugging Face-cache.

5. **Slutsats & Framåtblick (4:30 - 5:00)**
   - Sammanfatta rekommendationer: Gemini för maximal hastighet i molnet vs. Whisper+GPT-SW3 för 100% lokal integritet.
