# WikiRecentChanges

## Dataset Creation

This document describes the pipeline for creating the WikiRecentChanges dataset, which contains factual questions grounded in Wikidata with true and counterfactual contexts. The dataset has two splits:

- **mutable**: facts that changed in a target year (default: 2025)
- **stable**: facts that rarely change over time (biographical, biological, etc.)

---

## Pipeline Overview

```
Wikidata dump
    │
    ├── extract_triples_from_dump.py  → mutable triples (changed in target year)
    ├── extract_stable_entities.py    → stable triples
    │
    ├── get_wikipedia_links_for_entities.py  → add Wikipedia URLs
    ├── crawl_wikipedia_pages.py             → fetch Wikipedia page content
    │
    └── finalize_dataset.py  → generate questions, counterfactual answers, and paragraphs
```

The full pipeline is orchestrated by `create_dataset.sh`.

---

## Steps

### 1. Download the Wikidata Dump

```bash
DUMP_URL="https://dumps.wikimedia.org/wikidatawiki/entities/20251027/wikidata-20251202-all.json.gz"
aria2c -c -x4 -s4 --min-split-size=10M "$DUMP_URL"
pv wikidata-20251202-all.json.gz | gunzip > wikidata-20251202-all.json
```

The dump is large (~100 GB compressed). `aria2c` is used for parallel downloading and resumable downloads.

---

### 2. Extract Mutable Triples

```bash
python extract_triples_from_dump.py \
  --input_file wikidata-20251202-all.json \
  --output_file mutable_triples_2025_with_history.jsonl \
  --target_year 2025
```

Scans the Wikidata dump and retains entities with at least one claim from the target year for any of the tracked **mutable properties** (e.g., `position held`, `member of sports team`, `employer`, `headquarters location`). For each matching entity, the script records the newest value and its full history of previous values.

**Output schema (JSONL):**

| Field | Description |
|---|---|
| `subject_id` | Wikidata entity ID (e.g., `Q42`) |
| `label` | English label of the entity |
| `relation` | Wikidata property ID (e.g., `P39`) |
| `relation_label` | Human-readable property name |
| `new` | Most recent value `{id, qualifiers}` |
| `old` | List of previous values |
| `wikipedia_url` | URL of the entity's English Wikipedia article |

---

### 3. Extract Stable Triples

```bash
python extract_stable_entities.py \
  --input_file wikidata-20251202-all.json \
  --output_file stable_triples_with_history.jsonl \
  [--sample-size N --sample-output stable_sample.jsonl]
```

Filters entities that have at least one **stable property** claim (e.g., `place of birth`, `date of birth`, `country of citizenship`, `religion`). Non-stable claims are removed from the output.

Use `--sample-size` to randomly sample a subset for a more manageable split.

---

### 4. Fetch Wikipedia Links

```bash
python get_wikipedia_links_for_entities.py \
  --input_file mutable_triples_2025_with_history.jsonl \
  --output_file mutable_triples_2025_with_history_wiki_links.jsonl

python get_wikipedia_links_for_entities.py \
  --input_file stable_triples_with_history.jsonl \
  --output_file stable_triples_with_history_wiki_links.jsonl
```

Resolves Wikidata entity IDs to their English Wikipedia URLs (adds a `wiki_link` column).

---

### 5. Crawl Wikipedia Pages

```bash
python crawl_wikipedia_pages.py \
  --filtered-dataset mutable_triples_2025_with_history_wiki_links.jsonl \
  --checkpoint-file mutable_with_wikipedia.jsonl
```

Fetches the full Wikipedia page content for each entity and stores it as Markdown (infobox + headings + tables). Uses polite 1.5 s delays between requests and exponential backoff on rate-limit errors. Progress is checkpointed every 100 rows.

---

### 6. Finalize Dataset

```bash
python finalize_dataset.py \
  --input_file mutable_with_wikipedia.jsonl \
  --type mutable

python finalize_dataset.py \
  --input_file stable_with_wikipedia.jsonl \
  --type stable
```

Uses `google/gemma-3-12b-it` (via HuggingFace `pipeline`) to generate three things for each row in three sequential passes:

1. **Question** — from a template (e.g., *"Which sports team does {subject} play for?"*)
2. **Counterfactual answer** — a plausible but incorrect alternative to the true answer
3. **Counterfactual paragraph** — a short, realistic paragraph presenting the counterfactual as fact
4. **True paragraph** — a paraphrase of the relevant Wikipedia content confirming the true answer

Intermediate outputs are saved as `{type}_counter.jsonl`, `{type}_counter_para.jsonl`, and the final file as `{type}_final.jsonl`.

**Final output schema (JSONL → CSV):**

| Column | Description |
|---|---|
| `Question` | Templated question about the entity |
| `Answer` | True answer (current value from Wikidata) |
| `Counterfactual fact` | Plausible but incorrect alternative answer |
| `Context` | True paragraph grounded in Wikipedia |
| `Counterfactual Context` | Paragraph presenting the counterfactual as fact |

---

## Notes

- The Wikidata dump file is very large. Ensure you have sufficient disk space (~300 GB uncompressed).
- Wikipedia crawling is rate-limited to ~1.5 s/request. Full crawls over thousands of entities may take several hours.
- `finalize_dataset.py` requires a GPU with sufficient VRAM for `gemma-3-12b-it` (≥24 GB recommended).
