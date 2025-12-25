"""
Benchmark script for the full pipeline
"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import time
import json
import numpy as np
import soundfile as sf
import gc
import torch
from pathlib import Path
from pipeline import summarize, speak
from web_extractor import fetch_and_extract, is_url


def count_words(text: str) -> int:
    """Count words in text"""
    return len(text.split())


def format_time(seconds: float) -> str:
    """Format time in human-readable format"""
    if seconds < 1:
        return f"{seconds * 1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.1f}s"


def benchmark_item(
    item_path_or_url: str, item_type: str, output_dir: Path, summaries_dir: Path
):
    """
    Benchmark a single item (file or URL)

    Args:
        item_path_or_url: Path to file or URL
        item_type: 'file' or 'url'
        output_dir: Directory for audio output
        summaries_dir: Directory for summary output
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename
    if item_type == "url":
        from urllib.parse import urlparse

        parsed = urlparse(item_path_or_url)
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
        display_name = f"{domain}/{name}"
    else:
        filepath = Path(item_path_or_url)
        filename = filepath.stem
        display_name = filepath.name

    print(f"\n{'=' * 70}")
    print(f"Processing: {display_name} ({item_type.upper()})")
    print(f"{'=' * 70}")

    # Step 1: Get input text
    time_parsing = 0.0
    if item_type == "url":
        print("Fetching and parsing URL...")
        start_parse = time.time()
        try:
            raw = fetch_and_extract(item_path_or_url, save_to=None)
        except (ValueError, RuntimeError, ConnectionError) as e:
            print(f"Failed to fetch URL: {e}")
            return None
        time_parsing = time.time() - start_parse
        print(f"Parsed in {format_time(time_parsing)}")
    else:
        print("Reading file...")
        raw = Path(item_path_or_url).read_text(encoding="utf-8")

    input_chars = len(raw)
    input_words = count_words(raw)
    print(f"Input: {input_chars:,} chars, {input_words:,} words")

    # Step 2: Summarization
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\nSummarizing...")
    start_sum = time.time()
    summary = summarize(raw)
    time_sum = time.time() - start_sum

    summary_chars = len(summary)
    summary_words = count_words(summary)
    compression_ratio = input_chars / summary_chars if summary_chars > 0 else 0

    print(f"Summary: {summary_chars:,} chars, {summary_words:,} words")
    print(f"   Compression: {compression_ratio:.1f}x")
    print(f"   Time: {format_time(time_sum)}")
    print(f"   Throughput: {input_words / time_sum:.1f} words/sec (input)")
    print(f"   Summary rate: {summary_words / time_sum:.1f} words/sec (output)")

    # Save summary
    summary_path = summaries_dir / f"{filename}.txt"
    summary_path.write_text(summary, encoding="utf-8")
    print(f"Summary saved to: {summary_path}")

    # Step 3: TTS
    print("\nGenerating speech...")
    out_path = output_dir / f"{filename}.wav"
    start_tts = time.time()
    wav_path = speak(summary, out_path=str(out_path), voice="af_heart", speed=1.0)
    time_tts = time.time() - start_tts

    # Get audio file size and duration
    audio_size = Path(wav_path).stat().st_size if Path(wav_path).exists() else 0
    audio_duration = 0.0
    if Path(wav_path).exists():
        try:
            data, sample_rate = sf.read(wav_path)
            audio_duration = len(data) / sample_rate
        except Exception:
            audio_duration = 0.0

    print(f"Audio: {audio_size:,} bytes, {format_time(audio_duration)} duration")
    print(f"   Time: {format_time(time_tts)}")
    print(f"   Throughput: {summary_chars / time_tts:.1f} chars/sec")
    if audio_duration > 0:
        print(f"   Speech rate: {summary_chars / audio_duration:.1f} chars/sec (audio)")

    # Total time
    total_time = time_parsing + time_sum + time_tts
    print(f"\nTotal time: {format_time(total_time)}")
    if time_parsing > 0:
        print(
            f"   Breakdown: {format_time(time_parsing)} (parsing) + {format_time(time_sum)} (summarize) + {format_time(time_tts)} (TTS)"
        )
    else:
        print(
            f"   Breakdown: {format_time(time_sum)} (summarize) + {format_time(time_tts)} (TTS)"
        )

    del raw, summary
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    gc.collect()

    return {
        "filename": filename,
        "type": item_type,
        "input_chars": input_chars,
        "input_words": input_words,
        "summary_chars": summary_chars,
        "summary_words": summary_words,
        "compression_ratio": compression_ratio,
        "time_parsing": time_parsing,
        "time_summarize": time_sum,
        "time_tts": time_tts,
        "time_total": total_time,
        "audio_size": audio_size,
        "audio_duration": audio_duration,
    }


def analyze_performance(results):
    """Analyze performance and linearity"""
    if len(results) < 2:
        print("\nNeed at least 2 results for analysis")
        return

    print(f"\n{'=' * 70}")
    print("PERFORMANCE ANALYSIS")
    print(f"{'=' * 70}")

    # Separate by type
    file_results = [r for r in results if r["type"] == "file"]
    url_results = [r for r in results if r["type"] == "url"]

    # Overall statistic
    print("\n1. OVERALL STATISTICS")
    print("-" * 70)
    total_items = len(results)
    total_parsing = sum(r["time_parsing"] for r in results)
    total_summarize = sum(r["time_summarize"] for r in results)
    total_tts = sum(r["time_tts"] for r in results)
    total_time = sum(r["time_total"] for r in results)

    print(f"   Total items processed: {total_items}")
    print(f"   Total time: {format_time(total_time)}")
    print(
        f"   - Parsing (URLs only): {format_time(total_parsing)} ({total_parsing / total_time * 100:.1f}%)"
    )
    print(
        f"   - Summarization: {format_time(total_summarize)} ({total_summarize / total_time * 100:.1f}%)"
    )
    print(f"   - TTS: {format_time(total_tts)} ({total_tts / total_time * 100:.1f}%)")

    # Average times
    if total_items > 0:
        avg_parse = total_parsing / total_items
        avg_sum = total_summarize / total_items
        avg_tts = total_tts / total_items
        avg_total = total_time / total_items

        print("\n   Average per item:")
        print(f"   - Parsing: {format_time(avg_parse)}")
        print(f"   - Summarization: {format_time(avg_sum)}")
        print(f"   - TTS: {format_time(avg_tts)}")
        print(f"   - Total: {format_time(avg_total)}")

    # Linearity analysis for summarization
    if len(file_results) >= 2:
        print("\n2. LINEARITY ANALYSIS (Summarization vs Input Length)")
        print("-" * 70)
        try:
            from scipy import stats

            input_words = np.array([r["input_words"] for r in file_results])
            time_sum = np.array([r["time_summarize"] for r in file_results])

            slope, intercept, r_value, p_value, std_err = stats.linregress(
                input_words, time_sum
            )
            print(f"   Linear fit: time = {slope:.4f} * words + {intercept:.2f}")
            print(f"   R² = {r_value**2:.4f} (1.0 = perfect linear)")
            print(f"   Correlation: {r_value:.4f}")

            if r_value**2 > 0.95:
                print("   Strongly linear relationship")
            elif r_value**2 > 0.8:
                print("   Moderately linear relationship")
            else:
                print("   Not strongly linear")
        except ImportError:
            print("   scipy not available for linearity analysis")

    # Audio duration correlation analysis
    if len(results) >= 2:
        print("\n3. AUDIO DURATION CORRELATION")
        print("-" * 70)
        try:
            from scipy import stats

            audio_durations = np.array(
                [r["audio_duration"] for r in results if r["audio_duration"] > 0]
            )
            summary_chars_valid = np.array(
                [r["summary_chars"] for r in results if r["audio_duration"] > 0]
            )

            if len(audio_durations) >= 2:
                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    summary_chars_valid, audio_durations
                )
                print("   Audio duration vs Summary length:")
                print(
                    f"   Linear fit: duration = {slope:.6f} * chars + {intercept:.2f}"
                )
                print(f"   R² = {r_value**2:.4f}")
                print(f"   Correlation: {r_value:.4f}")

                if r_value**2 > 0.95:
                    print("   Strongly linear relationship")
                elif r_value**2 > 0.8:
                    print("   Moderately linear relationship")
                else:
                    print("   Not strongly linear")

                # Also check vs input length
                input_chars_valid = np.array(
                    [r["input_chars"] for r in results if r["audio_duration"] > 0]
                )
                if len(audio_durations) >= 2:
                    slope2, intercept2, r_value2, p_value2, std_err2 = stats.linregress(
                        input_chars_valid, audio_durations
                    )
                    print("\n   Audio duration vs Input length:")
                    print(
                        f"   Linear fit: duration = {slope2:.6f} * chars + {intercept2:.2f}"
                    )
                    print(f"   R² = {r_value2**2:.4f}")
                    print(f"   Correlation: {r_value2:.4f}")
        except ImportError:
            print("   scipy not available for correlation analysis")

    # Comparison: Files vs URLs
    if file_results and url_results:
        print("\n4. FILES vs URLS COMPARISON")
        print("-" * 70)
        avg_file_sum = np.mean([r["time_summarize"] for r in file_results])
        avg_url_sum = np.mean([r["time_summarize"] for r in url_results])
        avg_file_tts = np.mean([r["time_tts"] for r in file_results])
        avg_url_tts = np.mean([r["time_tts"] for r in url_results])
        avg_file_audio = np.mean(
            [r["audio_duration"] for r in file_results if r["audio_duration"] > 0]
        )
        avg_url_audio = np.mean(
            [r["audio_duration"] for r in url_results if r["audio_duration"] > 0]
        )

        print(f"   Files ({len(file_results)} items):")
        print(f"   - Avg summarize: {format_time(avg_file_sum)}")
        print(f"   - Avg TTS: {format_time(avg_file_tts)}")
        print(f"   - Avg audio duration: {format_time(avg_file_audio)}")
        print(f"\n   URLs ({len(url_results)} items):")
        print(
            f"   - Avg parsing: {format_time(np.mean([r['time_parsing'] for r in url_results]))}"
        )
        print(f"   - Avg summarize: {format_time(avg_url_sum)}")
        print(f"   - Avg TTS: {format_time(avg_url_tts)}")
        print(f"   - Avg audio duration: {format_time(avg_url_audio)}")


def main():
    """Run comprehensive benchmarks"""
    longreads_dir = Path("data/longreads")
    links_file = Path("data/links.txt")
    output_dir = Path("data/audios")
    summaries_dir = Path("data/summarisations")

    results = []
    total_start = time.time()

    # Process local longreads
    if longreads_dir.exists():
        text_files = sorted(
            [f for f in longreads_dir.glob("*.txt") if not f.name.startswith("web_")]
        )
        if text_files:
            print(f"Processing {len(text_files)} local longread(s)...")
            for filepath in text_files:
                try:
                    result = benchmark_item(
                        str(filepath), "file", output_dir, summaries_dir
                    )
                    if result:
                        results.append(result)
                except (ValueError, RuntimeError, IOError) as e:
                    error_msg = str(e)
                    if (
                        "out of memory" in error_msg.lower()
                        or "cuda" in error_msg.lower()
                    ):
                        print(f"\nError processing {filepath.name}: CUDA out of memory")
                        print("   The text is too long for the available GPU memory.")
                        print(
                            "   The text has been automatically truncated, but this file may still be too long."
                        )
                        print(
                            "   Consider processing shorter texts or using a GPU with more memory."
                        )
                    else:
                        print(f"\nError processing {filepath.name}: {e}")
                    import traceback

                    traceback.print_exc()

    # Process URLs from links.txt
    if links_file.exists():
        all_lines = links_file.read_text(encoding="utf-8").splitlines()
        urls = [
            line.strip() for line in all_lines if line.strip() and is_url(line.strip())
        ]
        if urls:
            print(f"\nProcessing {len(urls)} URL(s) from links.txt...")
            for url in urls:
                try:
                    result = benchmark_item(url, "url", output_dir, summaries_dir)
                    if result:
                        results.append(result)
                    else:
                        print(f"Warning: benchmark_item returned None for {url}")
                except (ValueError, RuntimeError, ConnectionError) as e:
                    error_msg = str(e)
                    if (
                        "out of memory" in error_msg.lower()
                        or "cuda" in error_msg.lower()
                    ):
                        print(f"\nError processing {url}: CUDA out of memory")
                        print("   The text is too long for the available GPU memory.")
                        print(
                            "   The text has been automatically truncated, but this URL may still be too long."
                        )
                        print(
                            "   Consider processing shorter texts or using a GPU with more memory."
                        )
                    else:
                        print(f"\nError processing {url}: {e}")
                    import traceback

                    traceback.print_exc()
        else:
            print(f"\nNo valid URLs found in {links_file}")
            if all_lines:
                print(f"Found {len(all_lines)} line(s) in links.txt:")
                for i, line in enumerate(all_lines, 1):
                    stripped = line.strip()
                    print(f"  Line {i}: {repr(stripped)} -> is_url: {is_url(stripped)}")
            else:
                print("File is empty or could not be read")
    else:
        print(f"\n{links_file} not found, skipping URL processing")

    if not results:
        print("No items processed!")
        return

    total_time = time.time() - total_start

    # Summary report
    print(f"\n{'=' * 70}")
    print("BENCHMARK SUMMARY")
    print(f"{'=' * 70}")
    print(f"\nTotal benchmark time: {format_time(total_time)}")
    print(
        f"\n{'Item':<25} {'Type':<6} {'Input':<12} {'Summary':<12} {'Parsing':<10} {'Summarize':<12} {'TTS':<12} {'Audio':<12} {'Total':<12}"
    )
    print("-" * 130)

    for r in results:
        parse_str = format_time(r["time_parsing"]) if r["time_parsing"] > 0 else "-"
        audio_str = format_time(r["audio_duration"]) if r["audio_duration"] > 0 else "-"
        print(
            f"{r['filename']:<25} {r['type']:<6} {r['input_words']:<12,} {r['summary_words']:<12,} "
            f"{parse_str:<10} {format_time(r['time_summarize']):<12} {format_time(r['time_tts']):<12} "
            f"{audio_str:<12} {format_time(r['time_total']):<12}"
        )

    # Calculate averages
    if len(results) > 1:
        avg_input = sum(r["input_words"] for r in results) / len(results)
        avg_summary = sum(r["summary_words"] for r in results) / len(results)
        avg_parse = sum(r["time_parsing"] for r in results) / len(results)
        avg_sum_time = sum(r["time_summarize"] for r in results) / len(results)
        avg_tts_time = sum(r["time_tts"] for r in results) / len(results)
        avg_total = sum(r["time_total"] for r in results) / len(results)

        avg_audio_duration = sum(r["audio_duration"] for r in results) / len(results)
        print("-" * 130)
        parse_avg = format_time(avg_parse) if avg_parse > 0 else "-"
        audio_avg = format_time(avg_audio_duration) if avg_audio_duration > 0 else "-"
        print(
            f"{'AVERAGE':<25} {'-':<6} {avg_input:<12,.0f} {avg_summary:<12,.0f} "
            f"{parse_avg:<10} {format_time(avg_sum_time):<12} {format_time(avg_tts_time):<12} "
            f"{audio_avg:<12} {format_time(avg_total):<12}"
        )

    # Performance analysis
    analyze_performance(results)

    # Save results to JSON
    results_file = Path("data/benchmark_results.json")
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(
            {"total_time": total_time, "total_items": len(results), "results": results},
            f,
            indent=2,
        )
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()
