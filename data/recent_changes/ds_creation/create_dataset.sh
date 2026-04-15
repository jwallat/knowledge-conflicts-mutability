#!/bin/bash

micromamba activate mut-conflict


# Config
DUMP_URL="https://dumps.wikimedia.org/wikidatawiki/entities/20251027/wikidata-20251202-all.json.gz"    
DUMP_FILE_NAME=${DUMP_URL##*/}

echo "Downloading dump: $DUMP_FILE_NAME"

FILTER_YEAR=2025


# Download Wikidata Dump
aria2c -c -x4 -s4 --min-split-size=10M \
  "$DUMP_URL" \
  > wikidump.log 2>&1 &


# Extract dump 2
pv $DUMP_FILE_NAME | gunzip > ${DUMP_FILE_NAME%.gz}.json


# Extract mutable triples
python extract_triples_from_dump.py --input_file ${DUMP_FILE_NAME%.gz}.json \
  --output_file mutable_triples_${FILTER_YEAR}_with_history.jsonl \
  --filter_year $FILTER_YEAR \


# Extract stable triples
python extract_stable_entities.py --input_file ${DUMP_FILE_NAME%.gz}.json \
  --output_file stable_triples_with_history.jsonl \


# Get Wikipedia pages for entities
# mutable
python get_wikipedia_links_for_entities.py --input_file mutable_triples_${FILTER_YEAR}_with_history.jsonl \
  --output_file mutable_triples_${FILTER_YEAR}_with_history_wiki_links.jsonl

# stable
python get_wikipedia_links_for_entities.py --input_file stable_triples_with_history.jsonl \
  --output_file stable_triples_with_history_wiki_links.jsonl


# Add contexts, questions, and counterfactual answers
python finalize_dataset.py --input_file \
    --type mutable \

python finalize_dataset.py --input_file \
    --type stable \


