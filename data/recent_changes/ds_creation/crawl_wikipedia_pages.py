import requests
from bs4 import BeautifulSoup
import pandas as pd
from urllib.parse import unquote
import time
from tqdm import tqdm


def extract_table_title(element, current_heading):
    """Get the most informative title for a Wikipedia table."""
    # 1. Caption
    caption = element.find("caption")
    if caption:
        title = caption.get_text(strip=True)
        if title:
            return title

    # 2. Look backwards for context
    prev = element.find_previous_sibling()
    while prev:
        # Bold paragraph (common in Wikipedia)
        if prev.name == "p":
            bold = prev.find("b")
            if bold and bold.get_text(strip=True):
                return f"Table: {bold.get_text(strip=True)}"

        # Heading before table
        if prev.name in ["h2", "h3", "h4"]:
            heading_text = prev.get_text(strip=True)
            if heading_text:
                return f"Table: {heading_text}"

        prev = prev.find_previous_sibling()

    # 3. Fallback to section heading
    if current_heading:
        return f"Table under: {current_heading}"

    # 4. Default
    return "Table"


def parse_table_with_spans(table):
    """Parse HTML table preserving colspan and rowspan"""
    # First pass: build a grid with proper cell placement
    grid = []
    rowspan_tracker = (
        {}
    )  # Track cells that span multiple rows: {col_index: (value, remaining_rows)}

    for tr in table.find_all("tr"):
        row = []
        col_index = 0

        for cell in tr.find_all(["th", "td"]):
            # Skip columns that are occupied by rowspan from previous rows
            while col_index in rowspan_tracker and rowspan_tracker[col_index][1] > 0:
                row.append(rowspan_tracker[col_index][0])
                rowspan_tracker[col_index] = (
                    rowspan_tracker[col_index][0],
                    rowspan_tracker[col_index][1] - 1,
                )
                if rowspan_tracker[col_index][1] == 0:
                    del rowspan_tracker[col_index]
                col_index += 1

            text = cell.get_text(strip=True)
            colspan = int(cell.get("colspan", 1))
            rowspan = int(cell.get("rowspan", 1))

            # Add the cell and handle colspan
            for i in range(colspan):
                row.append(text)
                if rowspan > 1:
                    rowspan_tracker[col_index] = (text, rowspan - 1)
                col_index += 1

        # Fill remaining rowspan cells at the end of the row
        while col_index in rowspan_tracker and rowspan_tracker[col_index][1] > 0:
            row.append(rowspan_tracker[col_index][0])
            rowspan_tracker[col_index] = (
                rowspan_tracker[col_index][0],
                rowspan_tracker[col_index][1] - 1,
            )
            if rowspan_tracker[col_index][1] == 0:
                del rowspan_tracker[col_index]
            col_index += 1

        if row:
            grid.append(row)

    if not grid:
        return "Empty table"

    # Make all rows the same length
    max_cols = max(len(row) for row in grid)
    for row in grid:
        while len(row) < max_cols:
            row.append("")

    # Build markdown table
    markdown_rows = []

    # Header
    if grid:
        markdown_rows.append("| " + " | ".join(grid[0]) + " |")
        markdown_rows.append("|" + "|".join(["---" for _ in grid[0]]) + "|")

    # Data rows
    for row in grid[1:]:
        markdown_rows.append("| " + " | ".join(row) + " |")

    return "\n".join(markdown_rows)


def get_wikipedia_for_llm(url, max_retries=3, initial_delay=1.0):
    """
    Fetch Wikipedia content with exponential backoff.

    Args:
        url: Wikipedia URL to fetch
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay between requests in seconds
    """
    if pd.isna(url) or not url:
        return None

    for attempt in range(max_retries):
        try:
            title = unquote(url.split("/wiki/")[-1])
            api_url = "https://en.wikipedia.org/w/api.php"
            params = {
                "action": "parse",
                "page": title,
                "format": "json",
                "prop": "text|displaytitle",
            }
            headers = {"User-Agent": "MyWikipediaBot/1.0 (your-email@example.com)"}

            response = requests.get(api_url, params=params, headers=headers, timeout=10)

            # Handle rate limiting (429) or server errors (5xx)
            if response.status_code == 429 or response.status_code >= 500:
                if attempt < max_retries - 1:
                    delay = initial_delay * (2**attempt)  # Exponential backoff
                    print(
                        f"Rate limited or server error (status {response.status_code}). Retrying in {delay}s..."
                    )
                    time.sleep(delay)
                    continue
                else:
                    print(f"Max retries reached for {url}")
                    return None

            response.raise_for_status()
            data = response.json()

            if "error" in data:
                print(f"API Error: {data['error']}")
                return None

            html = data["parse"]["text"]["*"]
            page_title = data["parse"]["title"]
            soup = BeautifulSoup(html, "html.parser")

            for element in soup.find_all(["script", "style", "sup"]):
                element.decompose()

            output = [f"# {page_title}\n"]

            # --- INFOBOX ---
            infobox = soup.find("table", {"class": "infobox"})
            if infobox:
                output.append("## Infobox\n")
                for row in infobox.find_all("tr"):
                    cells = row.find_all(["th", "td"])
                    if len(cells) == 2:
                        label = cells[0].get_text(strip=True)
                        value = cells[1].get_text(strip=True)
                        if label and value:
                            output.append(f"**{label}:** {value}<br>")
                    elif len(cells) == 1:
                        text = cells[0].get_text(strip=True)
                        if text:
                            output.append(f"### {text}")
                output.append("\n---\n")

            # --- MAIN CONTENT ---
            content_div = soup.find("div", {"class": "mw-parser-output"})
            current_heading = None
            first_paragraph = True

            if content_div:
                for element in content_div.children:
                    if element.name in ["h2", "h3", "h4"]:
                        for edit_link in element.find_all(
                            "span", {"class": "mw-editsection"}
                        ):
                            edit_link.decompose()
                        heading = element.get_text(strip=True)
                        if heading:
                            current_heading = heading
                            level = int(element.name[1])
                            output.append(f"\n{'#' * level} {heading}\n")
                    elif element.name == "p":
                        text = element.get_text(strip=True)
                        if text:
                            if first_paragraph:
                                output.append("## Overview\n")
                                first_paragraph = False
                            output.append(text + "\n")
                    elif element.name == "table" and "wikitable" in element.get(
                        "class", []
                    ):
                        try:
                            table_title = extract_table_title(element, current_heading)
                            output.append(f"\n### {table_title}\n")
                            output.append(parse_table_with_spans(element) + "\n")
                        except Exception as e:
                            print(f"Error parsing table: {e}")

            return "\n".join(output)

        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                delay = initial_delay * (2**attempt)
                print(f"Request error: {e}. Retrying in {delay}s...")
                time.sleep(delay)
            else:
                print(f"Max retries reached for {url}. Error: {e}")
                return None
        except Exception as e:
            import traceback

            traceback.print_exc()
            print(f"Error: {e}")
            return None

    return None


def crawl_wikipedia_with_delays(
    filtered_dataset,
    base_delay=1.0,
    save_every=100,
    checkpoint_file="wikipedia_checkpoint.csv",
):
    """
    Crawl Wikipedia with polite delays between requests.

    Args:
        filtered_dataset: DataFrame with wikipedia_url column
        base_delay: Base delay between requests in seconds (Wikipedia recommends 1-2 seconds)
        save_every: Save checkpoint every N rows
        checkpoint_file: File to save progress
    """
    # Add wikipedia_md column if it doesn't exist
    if "wikipedia_md" not in filtered_dataset.columns:
        filtered_dataset["wikipedia_md"] = None

    # Track timing for adaptive delays
    start_time = time.time()

    for idx, row in tqdm(filtered_dataset.iterrows(), total=len(filtered_dataset)):
        # Skip if already processed
        if pd.notna(filtered_dataset.at[idx, "wikipedia_md"]):
            continue

        url = row["wiki_link"]
        # event_name = row.get("event_label") or row.get("event", "Unknown")

        # print(f"\nProcessing {event_name}...")

        # Polite delay before each request
        time.sleep(base_delay)

        content = get_wikipedia_for_llm(url)

        if content:
            filtered_dataset.at[idx, "wikipedia_md"] = content
        else:
            print(f"⚠️ Failed to fetch content for {url}")
            filtered_dataset.at[idx, "wikipedia_md"] = None

        # Save checkpoint periodically
        if (idx + 1) % save_every == 0:
            filtered_dataset.to_csv(checkpoint_file, index=False)
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            print(
                f"\n✓ Checkpoint saved. Processed {idx + 1} rows at {rate:.2f} rows/sec"
            )

    # Final save
    filtered_dataset.to_json(checkpoint_file, index=False, lines=True, orient="records")

    print(f"\n✓ Completed! Total rows processed: {len(filtered_dataset)}")

    return filtered_dataset


def main(args):
    df = pd.read_json(args.filtered_dataset, lines=True)

    crawl_wikipedia_with_delays(
        df,
        base_delay=1.5,
        save_every=100,
        checkpoint_file=args.checkpoint_file,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Crawl Wikipedia pages with delays",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--filtered-dataset",
        "-i",
        type=str,
        required=True,
        help="Path to input filtered dataset JSONL file",
    )

    parser.add_argument(
        "--checkpoint-file",
        "-o",
        type=str,
        default="wikipedia_checkpoint.csv",
        help="Path to save checkpoint CSV file",
    )

    args = parser.parse_args()

    main(args)
