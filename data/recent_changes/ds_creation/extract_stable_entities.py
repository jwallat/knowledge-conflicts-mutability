"""
Extract stable entities from Wikidata dumps.

This script filters Wikidata entities based on stable properties (properties that
rarely change over time) and optionally samples the results.
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, Set

import pandas as pd


# Define stable properties that rarely change over time
STABLE_PROPERTIES: Set[str] = {
    # "P69",    # educated at
    "P103",  # native language
    # "P106",   # occupation
    "P140",  # religion
    "P172",  # ethnic group
    # "P373",   # Commons category
    # "P571",   # inception (for organizations)
    # "P576",   # dissolved, abolished, or demolished date
    "P577",  # publication date
    "P5824",  # voting system (stable for an electoral system)
    # "P641",   # sport (constant for athletes)
    "P27",  # country of citizenship
    "P19",  # place of birth
    "P20",  # place of death
    "P21",  # sex or gender
    "P22",  # father
    "P25",  # mother
    "P735",  # given name
    "P734",  # family name
    "P1477",  # birth name
    "P569",  # date of birth
    "P570",  # date of death
    "P102",  # political party (mostly stable, but can sometimes change)
    "P105",  # taxon rank (biological)
    # "P1705",  # native label
    # "P158",   # seal
    # "P178",   # developer (stable for software entities)
}


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", level=level)


def filter_stable_entities(
    df: pd.DataFrame, stable_properties: Set[str]
) -> pd.DataFrame:
    """
    Filter entities that have at least one stable property claim.

    Args:
        df: DataFrame containing Wikidata entities with 'claims' column
        stable_properties: Set of property IDs considered stable

    Returns:
        Filtered DataFrame with only stable properties in claims
    """
    logging.info(
        f"Filtering entities with stable properties from {len(df)} total entities"
    )

    # Filter rows that have at least one stable property
    df_stable = df[
        df["claims"].apply(
            lambda claims: any(prop in stable_properties for prop in claims.keys())
        )
    ].copy()

    logging.info(f"Found {len(df_stable)} entities with stable properties")

    # Remove claims that are not in stable properties
    df_stable["claims"] = df_stable["claims"].apply(
        lambda claims: {
            prop: vals for prop, vals in claims.items() if prop in stable_properties
        }
    )

    return df_stable


def sample_entities(
    df: pd.DataFrame, sample_size: int, random_state: int = 42
) -> pd.DataFrame:
    """
    Sample a random subset of entities.

    Args:
        df: DataFrame to sample from
        sample_size: Number of entities to sample
        random_state: Random seed for reproducibility

    Returns:
        Sampled DataFrame
    """
    if sample_size >= len(df):
        logging.warning(
            f"Sample size {sample_size} >= dataframe size {len(df)}, returning all entities"
        )
        return df

    logging.info(f"Sampling {sample_size} entities from {len(df)} total")
    return df.sample(n=sample_size, random_state=random_state)


def main(args) -> None:

    # Create output directory if it doesn't exist
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.sample_output:
        args.sample_output.parent.mkdir(parents=True, exist_ok=True)

    # Load input data
    logging.info(f"Loading entities from {args.input_file}")
    df = pd.read_json(args.input_file, lines=True)
    logging.info(f"Loaded {len(df)} entities")

    # Filter stable entities
    df_stable = filter_stable_entities(df, STABLE_PROPERTIES)

    # Save stable entities
    logging.info(f"Saving stable entities to {args.output_file}")
    df_stable.to_json(args.output_file, lines=True, orient="records")
    logging.info(f"Saved {len(df_stable)} stable entities")

    # Sample if requested
    if args.sample_size is not None:
        df_sampled = sample_entities(df_stable, args.sample_size, args.random_seed)
        logging.info(f"Saving sampled entities to {args.sample_output}")
        df_sampled.to_json(args.sample_output, lines=True, orient="records")
        logging.info(f"Saved {len(df_sampled)} sampled entities")


if __name__ == "__main__":
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Extract stable entities from Wikidata dumps",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input_file",
        "-i",
        type=Path,
        required=True,
        help="Path to input JSONL file containing extracted Wikidata entities",
    )

    parser.add_argument(
        "--output_file",
        "-o",
        type=Path,
        required=True,
        help="Path to output JSONL file for stable entities",
    )

    parser.add_argument(
        "--sample-size",
        "-s",
        type=int,
        default=None,
        help="Number of entities to randomly sample (optional)",
    )

    parser.add_argument(
        "--sample-output",
        type=Path,
        default=None,
        help="Path to output file for sampled entities (required if --sample-size is specified)",
    )

    parser.add_argument(
        "--random-seed", type=int, default=42, help="Random seed for sampling"
    )

    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable verbose logging"
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)

    # Validate arguments
    if args.sample_size is not None and args.sample_output is None:
        parser.error("--sample-output is required when --sample-size is specified")

    if not args.input.exists():
        parser.error(f"Input file does not exist: {args.input}")

    main(args)
