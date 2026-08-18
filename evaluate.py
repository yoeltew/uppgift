import os
import sys
import time
import json
from pathlib import Path

# Syfte: Automatiserad utvärdering och benchmarking av Gemini 1.5 Flash vs. Lokal Pipeline (Whisper + GPT-SW3)

def evaluate_audio_file(audio_path, prompt_text, gemini_api_key=None, run_local=True):
    results = {
        "file": os.path.basename(audio_path),
        "file_path": audio_path,
        "gemini": {},
        "local_pipeline": {}
    }

    # 1. Utvärdera Gemini (om API-nyckel finns)
    if gemini_api_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_api_key)
            generation_config = {
                "temperature": 0.1,
                "response_mime_type": "application/json",
            }
            model = genai.GenerativeModel("gemini-1.5-flash", generation_config=generation_config)

            start_t = time.time()
            audio_file = genai.upload_file(path=audio_path)
            while audio_file.state.name == "PROCESSING":
                time.sleep(0.5)
                audio_file = genai.get_file(audio_file.name)

            response = model.generate_content([prompt_text, audio_file])
            latency = time.time() - start_t
            
            try:
                genai.delete_file(audio_file.name)
            except Exception:
                pass

            raw_text = response.text
            is_valid_json = False
            parsed = None
            try:
                parsed = json.loads(raw_text)
                is_valid_json = True
            except Exception:
                pass

            results["gemini"] = {
                "status": "Success",
                "latency_seconds": round(latency, 2),
                "is_valid_json": is_valid_json,
                "char_count": len(raw_text),
                "violations_count": len(parsed.get("rule_violations", [])) if parsed and isinstance(parsed, dict) else 0,
                "raw_output": raw_text
            }
        except Exception as e:
            results["gemini"] = {
                "status": "Error",
                "error": str(e),
                "latency_seconds": None,
                "is_valid_json": False
            }
    else:
        results["gemini"] = {
            "status": "Skipped (Ingen GEMINI_API_KEY angiven)",
            "latency_seconds": None,
            "is_valid_json": False
        }

    # 2. Utvärdera Lokal Pipeline (Whisper + GPT-SW3)
    if run_local:
        try:
            import torch
            import whisper
            from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

            start_t = time.time()

            # Transkribering med Whisper
            device = "cuda" if torch.cuda.is_available() else "cpu"
            whisper_model = whisper.load_model("base", device=device)
            use_fp16 = torch.cuda.is_available()
            whisper_res = whisper_model.transcribe(audio_path, language="sv", fp16=use_fp16)
            transcript = whisper_res.get("text", "").strip()

            # Inferens med Vstorm/gpt-sw3-1.3b-instruct (Öppen svensk modell)
            model_name = os.getenv("MODEL_NAME", "Vstorm/gpt-sw3-1.3b-instruct")
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            if torch.cuda.is_available():
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4"
                )
                sw3_model = AutoModelForCausalLM.from_pretrained(
                    model_name, quantization_config=bnb_config, device_map="auto"
                )
            else:
                sw3_model = AutoModelForCausalLM.from_pretrained(
                    model_name, torch_dtype=torch.float32, device_map={"": "cpu"}
                )

            formatted_prompt = f"<|sammanhang|>{prompt_text}\nTranskribering:\n{transcript}<|användare|>Utvärdera samtalet enligt reglerna och svara endast med JSON.<|assistent|>"
            inputs = tokenizer(formatted_prompt, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            with torch.no_grad():
                outputs = sw3_model.generate(
                    **inputs,
                    max_new_tokens=300,
                    temperature=0.1,
                    pad_token_id=tokenizer.eos_token_id
                )

            raw_output = tokenizer.decode(outputs[0], skip_special_tokens=False)
            if "<|assistent|>" in raw_output:
                parsed_text = raw_output.split("<|assistent|>")[-1].replace("<|slut|>", "").strip()
            else:
                parsed_text = raw_output.strip()

            latency = time.time() - start_t

            is_valid_json = False
            parsed = None
            try:
                parsed = json.loads(parsed_text)
                is_valid_json = True
            except Exception:
                pass

            results["local_pipeline"] = {
                "status": "Success",
                "latency_seconds": round(latency, 2),
                "is_valid_json": is_valid_json,
                "transcript_length": len(transcript),
                "transcript_sample": transcript[:100] + "..." if len(transcript) > 100 else transcript,
                "char_count": len(parsed_text),
                "violations_count": len(parsed.get("rule_violations", [])) if parsed and isinstance(parsed, dict) else 0,
                "raw_output": parsed_text
            }
        except Exception as e:
            results["local_pipeline"] = {
                "status": "Error",
                "error": str(e),
                "latency_seconds": None,
                "is_valid_json": False
            }

    return results


def main():
    print("=" * 70)
    print("📊 BENCHMARK & UTVÄRDERING: QA AUDIO EVALUATOR")
    print("=" * 70)

    audio_dir = Path("audio_files")
    if not audio_dir.exists():
        print("❌ Mappen audio_files/ hittades inte.")
        sys.exit(1)

    audio_files = list(audio_dir.glob("*.mp3")) + list(audio_dir.glob("*.wav"))
    if not audio_files:
        print("❌ Inga mp3- eller wav-filer hittades i audio_files/")
        sys.exit(1)

    gemini_key = os.getenv("GEMINI_API_KEY", "")
    if not gemini_key:
        print("⚠️ Obs: GEMINI_API_KEY är inte angiven i miljövariablerna. Gemini-analysen hoppas över.")

    prompt_text = """Utvärdera kundtjänstsamtalet för regelbrott (svordomar, otrevlighet, saknad GDPR-id, glömmer bekräfta löst ärende).
Returnera endast giltig JSON:
{
  "overall_score": 85,
  "status": "Godkänd/Underkänd",
  "rule_violations": []
}"""

    all_results = []
    print(f"\nHittade {len(audio_files)} testfiler. Startar utvärdering...\n")

    for file_path in audio_files:
        print(f"🔄 Utvärderar: {file_path.name}...")
        res = evaluate_audio_file(str(file_path), prompt_text, gemini_api_key=gemini_key, run_local=True)
        all_results.append(res)

    # Spara till JSON-fil
    output_filename = "evaluation_results.json"
    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("📊 RESULTATÖVERSIKT BENCHMARK")
    print("=" * 70)
    print(f"{'Fil':<18} | {'Modell':<15} | {'Latency (s)':<12} | {'JSON Giltig':<12} | {'Status'}")
    print("-" * 70)

    for item in all_results:
        fname = item["file"]
        # Gemini row
        g = item.get("gemini", {})
        g_lat = f"{g.get('latency_seconds')}s" if g.get('latency_seconds') else "N/A"
        g_json = "✅ Ja" if g.get('is_valid_json') else "❌ Nej"
        print(f"{fname:<18} | {'Gemini 1.5':<15} | {g_lat:<12} | {g_json:<12} | {g.get('status')}")

        # Local row
        loc = item.get("local_pipeline", {})
        l_lat = f"{loc.get('latency_seconds')}s" if loc.get('latency_seconds') else "N/A"
        l_json = "✅ Ja" if loc.get('is_valid_json') else "❌ Nej"
        print(f"{'':<18} | {'Whisper+SW3':<15} | {l_lat:<12} | {l_json:<12} | {loc.get('status')}")
        print("-" * 70)

    print(f"\n✅ Alla utvärderingsresultat har sparats till: {output_filename}\n")


if __name__ == "__main__":
    main()
