"""
Extract text from a URL and save to file
"""

import sys
from pathlib import Path
from web_extractor import fetch_and_extract, is_url


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_url.py <URL> [output_file]")
        print("\nExample:")
        print("  python extract_url.py https://example.com/article")
        print("  python extract_url.py https://example.com/article output.txt")
        sys.exit(1)

    url = sys.argv[1]

    if not is_url(url):
        print(f"Error: '{url}' doesn't look like a valid URL")
        print("   URLs should start with http:// or https://")
        sys.exit(1)

    # Determine output file
    if len(sys.argv) >= 3:
        output_file = Path(sys.argv[2])
    else:
        # Auto-generate filename from URL
        from urllib.parse import urlparse

        parsed = urlparse(url)
        domain = parsed.netloc.replace("www.", "").split(".")[0]
        # Get a simple name from the path
        path_parts = [p for p in parsed.path.split("/") if p]
        if path_parts:
            name = path_parts[-1][:50]  # Use last path component, limit length
            name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
            if not name:
                name = "page"
        else:
            name = "index"

        output_file = Path(f"data/longreads/web_{domain}_{name}.txt")

    try:
        print(f"Extracting text from: {url}")
        print(f"Will save to: {output_file}\n")

        text = fetch_and_extract(url, save_to=output_file)

        print("\nSuccess!")
        print(f"   Extracted: {len(text):,} characters, {len(text.split()):,} words")

    except (ValueError, RuntimeError, ConnectionError, IOError) as e:
        print(f"\nError: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
