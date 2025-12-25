"""
Streamlit web interface
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import streamlit as st
import time
import io
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
from urllib.parse import urlparse

from pipeline import summarize, speak
from web_extractor import fetch_and_extract, is_url

st.set_page_config(page_title="Text Summarization & TTS Pipeline", layout="wide")

if "processing" not in st.session_state:
    st.session_state.processing = False
if "results" not in st.session_state:
    st.session_state.results = None

st.title("Longreads summarising audio generation")
st.markdown(
    "Upload a text file or enter a URL to generate a summary and audio narration."
)

# Sidebar for model info
with st.sidebar:
    st.header("About")
    st.markdown("""
    This pipeline:
    1. **Extracts** text from URLs or reads from files
    2. **Summarizes** using Qwen 2.5 1.5B Instruct
    3. **Generates** speech using Kokoro TTS
    
    Processing may take 1-2 minutes depending on text length.
    """)

    st.header("Settings")
    voice_option = st.selectbox(
        "Voice", ["af_heart", "af_bella", "af_sarah", "af_sky"], index=0
    )
    speed = st.slider("Speech Speed", 0.5, 2.0, 1.0, 0.1)

st.header("Input")
input_method = st.radio("Choose input method:", ["URL", "Text File"], horizontal=True)

input_data = None
input_type = None
filename = None

if input_method == "URL":
    url_input = st.text_input("Enter URL:", placeholder="https://example.com/article")
    if url_input:
        if is_url(url_input):
            input_data = url_input
            input_type = "url"
            # Generate filename from URL
            parsed = urlparse(url_input)
            domain = parsed.netloc.replace("www.", "").split(".")[0]
            path_parts = [p for p in parsed.path.split("/") if p]
            if path_parts:
                name = path_parts[-1][:50]
                name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
                if not name:
                    name = "page"
            else:
                name = "index"
            filename = f"web_{domain}_{name}"
        else:
            st.error("Please enter a valid URL (must start with http:// or https://)")
else:
    uploaded_file = st.file_uploader("Upload a text file", type=["txt"])
    if uploaded_file is not None:
        input_data = uploaded_file.read().decode("utf-8")
        input_type = "file"
        filename = Path(uploaded_file.name).stem

# Run button
run_button = st.button(
    "Run Pipeline",
    type="primary",
    disabled=(input_data is None or st.session_state.processing),
)

# Processing and results
if run_button and input_data is not None:
    st.session_state.processing = True
    st.session_state.results = None

    # Create output directories
    output_dir = Path("data/audios")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize results
    results = {
        "filename": filename or "output",
        "input_type": input_type,
        "input_chars": 0,
        "input_words": 0,
        "summary_chars": 0,
        "summary_words": 0,
        "compression_ratio": 0.0,
        "time_parsing": 0.0,
        "time_summarize": 0.0,
        "time_tts": 0.0,
        "time_total": 0.0,
        "audio_path": None,
        "summary": "",
        "logs": "",
    }

    # Capture logs
    log_capture = io.StringIO()

    # Progress container
    progress_container = st.container()

    with progress_container:
        st.info("Processing... This may take 1-2 minutes.")
        progress_bar = st.progress(0)
        status_text = st.empty()

    total_start = time.time()

    try:
        # Step 1: Get input text
        status_text.text("Step 1/3: Extracting text...")
        progress_bar.progress(10)

        start_parse = time.time()
        raw = ""

        if input_type == "url":
            with redirect_stdout(log_capture), redirect_stderr(log_capture):
                raw = fetch_and_extract(input_data, save_to=None)
        else:
            raw = input_data
            log_capture.write(f"Reading from file: {uploaded_file.name}\n")

        time_parsing = time.time() - start_parse
        results["time_parsing"] = time_parsing
        results["input_chars"] = len(raw)
        results["input_words"] = len(raw.split())

        log_capture.write(
            f"Input text: {results['input_chars']:,} characters, {results['input_words']:,} words\n"
        )

        # Step 2: Summarization
        status_text.text("Step 2/3: Summarizing... (this may take 30-90 seconds)")
        progress_bar.progress(40)

        start_sum = time.time()
        with redirect_stdout(log_capture), redirect_stderr(log_capture):
            log_capture.write("\nSummarizing...\n")
            summary = summarize(raw)

        time_sum = time.time() - start_sum
        results["time_summarize"] = time_sum
        results["summary"] = summary
        results["summary_chars"] = len(summary)
        results["summary_words"] = len(summary.split())
        results["compression_ratio"] = (
            results["input_chars"] / results["summary_chars"]
            if results["summary_chars"] > 0
            else 0
        )

        log_capture.write(f"\n=== SUMMARY ===\n{summary}\n\n")

        # Step 3: TTS
        status_text.text("Step 3/3: Generating speech...")
        progress_bar.progress(80)

        audio_path = output_dir / f"{results['filename']}.wav"
        start_tts = time.time()
        with redirect_stdout(log_capture), redirect_stderr(log_capture):
            log_capture.write("Generating speech...\n")
            wav_path = speak(
                summary, out_path=str(audio_path), voice=voice_option, speed=speed
            )

        time_tts = time.time() - start_tts
        results["time_tts"] = time_tts
        results["audio_path"] = wav_path
        results["time_total"] = time.time() - total_start

        log_capture.write(f"Done! Audio saved to {wav_path}\n")

        # Complete
        progress_bar.progress(100)
        status_text.text("Processing complete!")
        time.sleep(0.5)

        results["logs"] = log_capture.getvalue()
        st.session_state.results = results
        st.session_state.processing = False

        # Refresh to show results
        st.rerun()

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        log_capture.write(f"\n{error_msg}\n")
        results["logs"] = log_capture.getvalue()
        st.session_state.results = results
        st.session_state.processing = False
        st.error(error_msg)
        st.rerun()

# Display results
if st.session_state.results is not None and not st.session_state.processing:
    results = st.session_state.results

    st.header("Results")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Generated Audio")
        if results["audio_path"] and Path(results["audio_path"]).exists():
            audio_file = open(results["audio_path"], "rb")
            audio_bytes = audio_file.read()
            st.audio(audio_bytes, format="audio/wav")
            audio_file.close()
        else:
            st.error("Audio file not found")

    with col2:
        st.subheader("Statistics")

        st.metric(
            "Compression Ratio",
            f"{results['compression_ratio']:.1f}x",
            help="How much smaller the summary is compared to the original",
        )

        st.markdown("**Time Breakdown:**")

        if results["time_parsing"] > 0:
            st.write(f"Parsing: {results['time_parsing']:.2f}s")

        st.write(f"Summarization: {results['time_summarize']:.1f}s")
        st.write(f"TTS: {results['time_tts']:.2f}s")
        st.write(f"**Total: {results['time_total']:.1f}s**")

        st.markdown("**Text Statistics:**")
        st.write(
            f"Input: {results['input_chars']:,} chars, {results['input_words']:,} words"
        )
        st.write(
            f"Summary: {results['summary_chars']:,} chars, {results['summary_words']:,} words"
        )

    with st.expander("Summary Text", expanded=False):
        st.write(results["summary"])
        st.download_button(
            label="Download Summary",
            data=results["summary"],
            file_name=f"{results['filename']}_summary.txt",
            mime="text/plain",
        )

    with st.expander("Processing Logs", expanded=False):
        st.code(results["logs"], language=None)
        st.download_button(
            label="Download Logs",
            data=results["logs"],
            file_name=f"{results['filename']}_logs.txt",
            mime="text/plain",
        )
