import argparse
import json
import urllib.parse
from tqdm import tqdm

# Configuration
# NUM_RESULTS_NEEDED = 10000
INPUT_FILE = "wikidata-20251202-all.json"
OUTPUT_FILE = "extracted_triplets_2025_with_history.jsonl"
TIME_QUALIFIERS = {"P580": "start", "P582": "end", "P585": "point_in_time"}
# TARGET_YEAR = "2025"

MUTABLE_PROPERTIES = {
    "P39": "position held",
    "P54": "member of sports team",
    "P1532": "country for sport",
    "P413": "position played",
    "P108": "employer",
    "P166": "award received",
    "P463": "member of (organization)",
    "P488": "chairperson",
    "P1365": "replaces",
    "P4100": "U.S. Congressional district represented",
    "P2389": "office contested",
    "P1310": "statement disputed by",
    "P2868": "subject has role",
    "P710": "participant",
    "P793": "significant event",
    "P159": "headquarters location",
    "P551": "residence",
    "P937": "place of work",
    "P1308": "officeholder",
    "P1309": "speaker",
    "P1830": "owner of",
    "P1619": "date of official opening",
    "P3999": "date of official closure",
    "P575": "time of discovery or invention",
    "P571": "inception",
    "P576": "dissolved, abolished, or demolished date",
}
TARGET_RELATIONS = set(MUTABLE_PROPERTIES.keys())


def is_in_target_year(time_string, target_year):
    return time_string and time_string.startswith(f"+{target_year}")


def get_sort_key(entry):
    """
    Extracts a date string for sorting.
    Prioritizes point_in_time, then start, then end.
    """
    q = entry.get("qualifiers", {})
    # Use a default low value for entries without dates so they appear at the start of history
    return (
        q.get("point_in_time")
        or q.get("start")
        or q.get("end")
        or "+0000-00-00T00:00:00Z"
    )


def get_value_from_snak(snak):
    datavalue = snak.get("datavalue", {})
    v_type = datavalue.get("type")
    val = datavalue.get("value")
    if v_type == "wikibase-entityid":
        return val.get("id")
    if v_type == "quantity":
        return val.get("amount")
    if v_type == "time":
        return val.get("time")
    return str(val) if val else None


def extract_time_metadata(qualifiers, target_year):
    meta = {}
    has_target_year = False
    for q_id, label in TIME_QUALIFIERS.items():
        if q_id in qualifiers:
            t_val = (
                qualifiers[q_id][0].get("datavalue", {}).get("value", {}).get("time")
            )
            if t_val:
                meta[label] = t_val
                if is_in_target_year(t_val, target_year=target_year):
                    has_target_year = True
    return meta, has_target_year


def process_wikidata_dump(input_path, output_path, relations_filter, target_year):
    with open(input_path, "r", encoding="utf-8") as f_in, open(
        output_path, "w", encoding="utf-8"
    ) as f_out:

        num_results_found = 0

        for line in tqdm(
            f_in, desc="Processing Wikidata dump", total=120000000, mininterval=5
        ):
            line = line.strip()
            if not line or line in ["[", "]"]:
                continue
            if line.endswith(","):
                line = line[:-1]

            # if num_results_found >= NUM_RESULTS_NEEDED:
            #     break

            try:
                entity = json.loads(line)
            except json.JSONDecodeError:
                continue

            en_label = entity.get("labels", {}).get("en", {}).get("value")
            en_wiki_title = entity.get("sitelinks", {}).get("enwiki", {}).get("title")
            if not en_label or not en_wiki_title:
                continue

            en_wiki_url = f"https://en.wikipedia.org/wiki/{urllib.parse.quote(en_wiki_title.replace(' ', '_'))}"
            claims = entity.get("claims", {})

            for rel_id in relations_filter:
                if rel_id not in claims:
                    continue

                # 1. Collect all entries for this specific relation
                all_entries = []
                relation_has_target_year = False

                for statement in claims[rel_id]:
                    val = get_value_from_snak(statement.get("mainsnak", {}))
                    if not val:
                        continue

                    time_meta, contains_target_year = extract_time_metadata(
                        statement.get("qualifiers", {}), target_year=target_year
                    )
                    if contains_target_year:
                        relation_has_target_year = True
                    all_entries.append({"id": val, "qualifiers": time_meta})

                # 2. Only proceed if at least one entry in this relation is from the target year
                if relation_has_target_year:
                    # Sort entries by date (ascending)
                    all_entries.sort(key=get_sort_key)

                    # The "newest" is the last item in the sorted list
                    newest_entry = all_entries[-1]
                    history = all_entries[:-1]

                    result = {
                        "subject_id": entity.get("id"),
                        "label": en_label,
                        "relation": rel_id,
                        "relation_label": MUTABLE_PROPERTIES.get(rel_id),
                        "new": newest_entry,
                        "old": history,
                        "wikipedia_url": en_wiki_url,
                    }
                    f_out.write(json.dumps(result) + "\n")
                    num_results_found += 1
                    if num_results_found % 100 == 0:
                        print(f"Found {num_results_found} results so far.")


if __name__ == "__main__":
    print("Processing...")
    print("Done.")

    # Add args for input file, output file, and target year
    parser = argparse.ArgumentParser(
        description="Extract triplets with historical context from Wikidata dump."
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=INPUT_FILE,
        help="Path to the Wikidata JSON dump file.",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=OUTPUT_FILE,
        help="Path to the output JSONL file.",
    )
    parser.add_argument(
        "--target_year",
        type=str,
        default="2025",
        help="Target year to filter changes.",
    )
    args = parser.parse_args()

    process_wikidata_dump(
        args.input_file, args.output_file, TARGET_RELATIONS, args.target_year
    )
