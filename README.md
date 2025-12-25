# Longreads summarising audio generation

A local pipeline that summarizes text using Qwen 2.5 and generates speech using Kokoro TTS. Supports both text files and web URLs.

## Project Structure

```
labFinal/
├── pipeline.py              # Main pipeline script
├── web_extractor.py         # Web page text extraction module
├── extract_url.py           # Standalone URL extraction tool
├── benchmark.py             # Comprehensive benchmarking script
├── app.py                   # Streamlit web interface
├── requirements.txt         # Python dependencies
├── README.md               # This file
│
└── data/
    ├── longreads/          # Input text files (local longreads)
    ├── links.txt           # URLs to process (one per line)
    ├── summarisations/     # Generated summaries
    ├── audios/             # Generated audio files (.wav)
    └── benchmark_results.json  # Benchmark results
```

## Components

### 1. Pipeline (`pipeline.py`)
Main script that processes text through the full pipeline:
- **Input**: Text file path or URL
- **Process**: Summarization → Text-to-Speech
- **Output**: Audio file (.wav)

### 2. Web Extractor (`web_extractor.py`)
Text from web pages extracting module:
- Tries static HTML parsing first (fast)
- Automatically falls back to Playwright for JavaScript-rendered pages
- Uses trafilatura for text extraction

### 3. Extract URL (`extract_url.py`)
Text from URLs extracting tool:
- Fetches and parses web pages
- Saves extracted text to files
- Useful for testing web extraction independently

### 4. Web Interface (`app.py`)
Streamlit web application:
- Upload text files or enter URLs
- Real-time processing with progress indicators
- Audio player with statistics display
- Expandable summary and log sections
- Download options for results

### 5. Benchmark (`benchmark.py`)
Benchmarking and performance analysis:
- Processes all files in `data/longreads/`
- Processes all URLs from `data/links.txt`
- Tracks timing for: web parsing, summarization, TTS
- Saves summaries and audio files
- Performs linearity analysis
- Generates detailed performance reports

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. For JavaScript-rendered pages (optional, auto-installed if needed):
```bash
pip install playwright
playwright install chromium
```

Note: All dependencies including `trafilatura` and `requests` are listed in `requirements.txt` and will be installed with step 1.

## Usage

### Basic Pipeline

Process a local text file:
```bash
python pipeline.py data/longreads/example_1.txt
```

Process a URL:
```bash
python pipeline.py https://example.com/article
```

### Extract Text from URL

Extract text from a URL and save to file:
```bash
python extract_url.py https://example.com/article
python extract_url.py https://example.com/article output.txt
```

### Web Interface (Streamlit)

Launch the interactive web interface:
```bash
streamlit run app.py
```

The web interface provides:
- **Input options**: Upload a text file or enter a URL
- **Real-time processing**: Progress indicators and status updates
- **Audio player**: Listen to generated audio directly in the browser
- **Statistics**: Compression ratio and time breakdown for each step
- **Expandable sections**: View summary text and processing logs
- **Download options**: Download summary and logs as text files

### Benchmarking

Run comprehensive benchmarks on all longreads and URLs:
```bash
python benchmark.py
```

This will:
- Process all `.txt` files in `data/longreads/` (excluding web-extracted files)
- Process all URLs from `data/links.txt`
- Track timing for each step (parsing, summarization, TTS)
- Save summaries to `data/summarisations/`
- Save audio files to `data/audios/`
- Generate performance analysis and save results to `data/benchmark_results.json`

## How It Works

### Pipeline Flow

1. **Input Detection**
   - Automatically detects if input is a URL or file path
   - URLs: Fetches and extracts text from web page
   - Files: Reads text directly

2. **Web Page Processing** (for URLs only)
   - Tries static HTML fetching first
   - If that fails (JavaScript-rendered page), uses Playwright
   - Extracts clean text using trafilatura
   - Optionally saves extracted text to `data/longreads/`

3. **Summarization**
   - Uses Qwen 2.5 1.5B Instruct model
   - Generates concise paragraph summary
   - Saves summary to `data/summarisations/` (in benchmark mode)

4. **Text-to-Speech**
   - Uses Kokoro TTS
   - Generates audio narration
   - Saves to `data/audios/`

### Web Extraction Strategy

The web extractor uses a two-tier approach:

1. **Static HTML** (fast, for most sites)
   - Direct HTTP request
   - Text extraction with trafilatura

2. **Playwright** (for JavaScript-rendered pages)
   - Launches headless Chromium browser
   - Waits for JavaScript to execute
   - Extracts rendered HTML
   - Automatically used if static extraction fails

## Configuration

### Input Files

- **Local longreads**: Place `.txt` files in `data/longreads/`
- **URLs**: Add URLs (one per line) to `data/links.txt`

### Output Directories

- `data/summarisations/` - Generated summaries
- `data/audios/` - Generated audio files
- `data/longreads/` - Web-extracted text (optional)

## Dependencies

### Core
- `torch` - PyTorch for model inference
- `transformers` - Hugging Face transformers
- `soundfile` - Audio file I/O
- `kokoro` - Kokoro TTS library
- `numpy` - Numerical operations

### Web Scraping
- `trafilatura` - Text extraction (required)
- `requests` - HTTP requests (required)
- `playwright` - Browser automation (optional, for JS pages)

### Analysis (optional)
- `scipy` - For linearity analysis in benchmarks

### Web Interface
- `streamlit` - Web UI framework

## Performance

The benchmark script tracks:
- **Parsing time**: Web page fetching and text extraction (URLs only)
- **Summarization time**: Model inference time
- **TTS time**: Audio generation time
- **Total time**: End-to-end processing time
