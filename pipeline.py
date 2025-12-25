"""
Summarize text with Qwen2.5 and generate speech with Kokoro TTS
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import soundfile as sf
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from kokoro import KPipeline
import numpy as np
import sys
import pathlib
import torch
from web_extractor import fetch_and_extract, is_url

# --- Summarizer ---
print("Loading summarizer (Qwen 2.5 1.5B)...")
SUM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(SUM_MODEL)
model = AutoModelForCausalLM.from_pretrained(SUM_MODEL, device_map="auto", dtype="auto")
summarizer = pipeline(
    "text-generation", model=model, tokenizer=tok, max_new_tokens=300, do_sample=False
)


def summarize(text: str, max_tokens: int = 10000) -> str:
    """
    Summarize text using Qwen model

    Args:
        text: Input text to summarize
        max_tokens: Maximum number of tokens in input text (default: 10000)
                    Further reduced to prevent OOM on 8GB GPUs with memory fragmentation

    Returns:
        Summarized text
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # Check token count and truncate
    tokens = tok.encode(text, add_special_tokens=False)
    if len(tokens) > max_tokens:
        print(
            f"Warning: Input text is too long ({len(tokens):,} tokens). Truncating to {max_tokens:,} tokens."
        )
        truncated_tokens = tokens[:max_tokens]
        text = tok.decode(truncated_tokens, skip_special_tokens=True)
        del truncated_tokens

    prompt = f"Summarize the following text into one concise paragraph:\n\n{text}\n\nSummary:"

    with torch.no_grad():
        out = summarizer(prompt)[0]["generated_text"]

    result = out.split("Summary:")[-1].strip()

    del out, prompt, tokens
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return result


# --- Kokoro TTS ---
print("Loading Kokoro TTS...")
tts = KPipeline(lang_code="a")


def speak(text: str, out_path="narration.wav", voice="af_heart", speed=1.0):
    """Generate speech from text using Kokoro TTS"""
    generator = tts(text, voice=voice, speed=speed, split_pattern=r"\n+")
    audio = np.concatenate([a for _, _, a in generator])
    sf.write(out_path, audio, 24000)

    del generator, audio

    return out_path


# --- Main ---
if __name__ == "__main__":
    input_arg = sys.argv[1] if len(sys.argv) > 1 else None

    if input_arg is None:
        filename = "example_1"
        path = f"data/longreads/{filename}.txt"
        raw = pathlib.Path(path).read_text(encoding="utf-8")
        print(f"Reading from file: {path}")
    elif is_url(input_arg):
        # Input is a URL
        url = input_arg
        print(f"Processing URL: {url}")

        # Generate filename from URL
        from urllib.parse import urlparse

        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "").split(".")[0]
        filename = f"web_{domain}"

        # Extract text
        save_path = pathlib.Path(f"data/longreads/{filename}.txt")
        raw = fetch_and_extract(url, save_to=save_path)
    else:
        # Input is a file path
        path = input_arg
        filename = pathlib.Path(path).stem
        raw = pathlib.Path(path).read_text(encoding="utf-8")
        print(f"Reading from file: {path}")

    print(f"\nInput text: {len(raw):,} characters, {len(raw.split()):,} words")
    print("\nSummarizing...")
    summary = summarize(raw)
    print("\n=== SUMMARY ===\n", summary, "\n")
    print("Generating speech...")
    wav = speak(summary, out_path=f"data/audios/{filename}.wav")
    print(f"Done! Audio saved to {wav}")
