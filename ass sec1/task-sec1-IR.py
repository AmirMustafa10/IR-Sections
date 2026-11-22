from pathlib import Path
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


def setup_nltk_resources() -> None:
    """Download required NLTK packages silently if not already installed."""
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)


def clean_line_tokens(raw_tokens, stop_words):
    """
    filter a single text line out stopwords and punctuation.
    Args:
        raw_tokens: set of tokens.
        stop_words: set of lowercase stopwords.

    Returns => list: Filtered list of alphanumeric tokens.
    """
    # Keep only alphanumeric () tokens that are not in the stop words set
    filtered_tokens = [token for token in raw_tokens if token.lower() not in stop_words]

    return filtered_tokens


def tokenize_line(line):
    """
    Args:
        line: Input line of text.

    Returns => list: list of alphanumeric tokens.
    """

    return [w for w in word_tokenize(line) if w.isalnum()]


def process_document(input_doc, output_doc):
    """
    Read a text document, apply tokenization and stopword removal,
    and write the cleaned content to a new document.

    input_doc: Path to the source text file.
    output_doc: Path where the cleaned text file will be saved.

    Returns:
    dict[str, int | float]:
        A dictionary containing:
            - before_count (int): Number of words before processing.
            - after_count (int): Number of words after processing.
            - reduction_percentage (float): Percentage reduction in word count.
    """

    if not input_doc.exists():
        raise FileNotFoundError(f"Source file not found: {input_doc}")

    # Load English stopwords once into a hash set for O(1) lookup speed
    stop_words = set(stopwords.words("english"))

    total_before = 0
    total_after = 0
    cleaned_lines = []

    # Read input file line by line using UTF-8 encoding
    with input_doc.open(mode="r", encoding="utf-8") as infile:
        for line in infile:
            # Count raw alphanumeric words before stopword removal for stats
            raw_words = tokenize_line(line)
            total_before += len(raw_words)

            # Filter out stopwords
            filtered_words = clean_line_tokens(raw_words, stop_words)
            total_after += len(filtered_words)

            # Reconstruct the line if it contains remaining words
            if filtered_words:
                cleaned_lines.append(" ".join(filtered_words))

    # Ensure the parent directory for the output file exists
    output_doc.parent.mkdir(parents=True, exist_ok=True)

    # Write cleaned lines to the target document
    with output_doc.open(mode="w", encoding="utf-8") as outfile:
        outfile.write("\n".join(cleaned_lines) + "\n")

    # Calculate reduction percentage safely
    reduction_pct = (
        ((total_before - total_after) / total_before) * 100.0
        if total_before > 0
        else 0.0
    )

    return {
        "before_count": total_before,
        "after_count": total_after,
        "reduction_percentage": reduction_pct,
    }


if __name__ == "__main__":
    # setup_nltk_resources() # only at the first time

    # Define file paths for input and output documents
    source_doc = Path("tech_doc.txt")
    target_doc = Path("cleaned_tech_doc.txt")

    # Execute the document processing pipeline
    stats = process_document(source_doc, target_doc)

    # Print summary metrics
    print(f"Input file processed: '{source_doc}'")
    print(f"Cleaned output saved to: '{target_doc}'")
    print(f"Total words before removal: {stats['before_count']}")
    print(f"Total words after removal: {stats['after_count']}")
    print(f"Percentage reduction: {stats['reduction_percentage']:.2f}%")
