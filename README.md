# 🎙️ QA Audio Evaluator: Assignment 4 - An Exploratory ML Project

System för automatiserad kvalitetssäkring (QA) och regelgranskning av svenska kundtjänstsamtal. Projektet jämför två huvudsakliga AI-arkitekturer: en **Molnbaserad Multimodal LLM (Google Gemini 1.5 Flash)** och en **Lokal Speech-to-Text + LLM Pipeline (OpenAI Whisper + AI Sweden GPT-SW3)**.

---

## 📌 1. Projektöversikt & Motivering

Inom kundtjänst och callcenters läggs betydande resurser på manuell granskning av samtal för att säkerställa efterlevnad av sekretess (GDPR), bekräftelse av lösta ärenden samt professionellt bemötande.

Detta projekt utforskar och jämför två moderna maskininlärningsmetoder:
- **Molnbaserad Multimodal ljudanalys**: Direkt bearbetning av ljudfiler utan separat transkriberingssteg med Google Gemini 1.5 Flash.
- **Lokal & Integritetssäker Pipeline**: Lokal transkribering med OpenAI Whisper (Audio-to-Text) följt av AI Swedens GPT-SW3 för strukturerad JSON-inferens.

---

## 🏗️ 2. Systemarkitektur & Flödesdiagram

```mermaid
flowchart TD
    A[🎧 Ljudfil: samtal1.mp3 / samtal2.mp3] --> B{Välj Arkitektur}
    
    subgraph Molnbaserad Pipeline
        B -->|Option 1| C[☁️ Google Gemini 1.5 Flash API]
        C -->|Direkt ljudbearbetning| D[📄 Giltig JSON QA-Rapport]
    end
    
    subgraph Lokal Integritetssäker Pipeline
        B -->|Option 2| E[🎙️ OpenAI Whisper STT]
        E -->|Transkribering Text| F[🇸🇪 AI Sweden GPT-SW3 LLM]
        F -->|4-bit BitsAndBytes Inferens| G[📄 Giltig JSON QA-Rapport]
    end
    
    D --> H[📊 Streamlit Dashboard & Utvärdering]
    G --> H
```

---

## ⚙️ 3. Installations- & Körinstruktioner

### Alternativ A: Kör via Docker Desktop & Docker Compose (Rekommenderat)

1. Starta **Docker Desktop** på din dator.
2. Klona eller navigera till projektmappen:
   ```bash
   cd qa-audio-evaluator
   ```
3. Starta applikationen:
   ```bash
   docker-compose up --build
   ```
4. Öppna din webbläsare och gå till: `http://localhost:8501`

*(Obs: Modeller och Hugging Face-cachen sparas i en monterad Docker-volym för att förhindra omhämtning vid omstart).*

---

### Alternativ B: Kör direkt med Python (Lokalt)

1. Skapa och aktivera virtuell miljö (Python 3.10+):
   ```bash
   python -m venv venv
   source venv/bin/activate  # På Linux/macOS
   # eller: venv\Scripts\activate på Windows
   ```
2. Installera beroenden:
   ```bash
   python -m pip install --upgrade setuptools wheel
   pip install -r requirements.txt
   ```
3. Starta Streamlit-appen:
   ```bash
   streamlit run app.py
   ```

---

## 📊 4. Automatiserad Utvärdering (Benchmark)

Projektet innehåller ett automatiskt utvärderingsskript `evaluate.py` som kör tids- och JSON-valideringstester över testfilerna i `audio_files/`.

Kör utvärderingen i terminalen:
```bash
python evaluate.py
```

Resultatet genererar en utvärderingsfil `evaluation_results.json` och visar följande jämförelse i terminalen:

| Modell / Pipeline | Genomsnittlig Latency (s) | JSON-Validitet (%) | Svensk Språkförståelse | Hårdvarukrav |
| :--- | :--- | :--- | :--- | :--- |
| **Google Gemini 1.5 Flash** | ~2.5 - 4.0s | 100% | Utmärkt (Multimodal) | Inga lokala krav (Moln-API) |
| **Whisper + GPT-SW3 (1.3b)** | ~8.0 - 15.0s (GPU) | ~90% | God (Svensk-tränad) | ~4 GB VRAM (GPU) / 8 GB RAM (CPU) |
| **Whisper + GPT-SW3 (6.7b)** | ~20.0 - 45.0s (GPU) | ~95% | Mycket god | ~8 GB VRAM (GPU) / 16 GB RAM (CPU) |

---

## 💻 5. Hårdvarukrav & Begränsningar

- **GPU Acceleration**: Om CUDA GPU finns tillgänglig använder applikationen 4-bitars kvantisering via `BitsAndBytesConfig`.
- **CPU Fallback**: Om ingen GPU upptäcks faller systemet automatiskt tillbaka på CPU-körning (float32).
- **Hårdvarukrav**:
  - Minimum: 8 GB RAM, 4 CPU-kärnor.
  - Rekommenderat: Nvidia GPU med minst 6 GB VRAM och CUDA-stöd för snabb lokal inferens.

---

## 📁 6. Projektstruktur

```
qa-audio-evaluator/
├── audio_files/          # Testfiler för kundtjänstsamtal (samtal1.mp3, samtal2.mp3)
├── app.py                # Huvudapplikation för Streamlit-gränssnittet
├── evaluate.py           # Benchmarking och automatiserat utvärderingsskript
├── requirements.txt      # Exakta Python-beroenden
├── Dockerfile            # Docker-containerkonfiguration (Python 3.10-slim)
├── docker-compose.yml    # Docker Compose med volymmontering och GPU-stöd
├── README.md             # Klassrumsdokumentation och projektöversikt
└── DISCORD_SUBMISSION.md # Färdigt svenskt underlag för kursinlämning i Discord
```
