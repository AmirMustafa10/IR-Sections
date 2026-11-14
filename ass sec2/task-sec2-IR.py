from pathlib import Path
import nltk
from nltk.corpus import wordnet
from nltk.stem import (
    LancasterStemmer,
    PorterStemmer,
    SnowballStemmer,
    WordNetLemmatizer,
)
from nltk.tokenize import word_tokenize


def setup_nltk_resources() -> None:
    """Download required NLTK data packages silently if not already present."""
    resources = [
        "punkt",
        "punkt_tab",
        "wordnet",
        "omw-1.4",
        "averaged_perceptron_tagger",
        "averaged_perceptron_tagger_eng",
    ]
    for resource in resources:
        nltk.download(resource, quiet=True)


def get_wordnet_pos(treebank_tag):
    """
    Map Penn Treebank POS tags (e.g., VBG, VBD, NN) to WordNet POS constants.

    treebank_tag: POS tag returned by nltk.pos_tag().

    Returns = > str: Corresponding WordNet POS constant (defaults to NOUN).
    """
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("N"):
        return wordnet.NOUN
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def stem_file_to_file(input_doc, output_doc):
    """
    1. Open a .txt file, stem each token using PorterStemmer,
    and save the result to a new file.

    input_doc: Source text file path.
    output_doc: Target file path for stemmed tokens.
    """

    if not input_doc.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_doc}")

    porter = PorterStemmer()
    stemmed_lines = []

    with input_doc.open(mode="r", encoding="utf-8") as infile:
        for line in infile:
            tokens = word_tokenize(line)

            # Stem alphanumeric tokens and keep punctuation intact or filter cleanly
            stemmed_tokens = [porter.stem(token) for token in tokens if token.isalnum()]
            if stemmed_tokens:
                stemmed_lines.append(" ".join(stemmed_tokens))

    output_doc.parent.mkdir(parents=True, exist_ok=True)
    with output_doc.open(mode="w", encoding="utf-8") as outfile:
        outfile.write("\n".join(stemmed_lines) + "\n")


def compare_morphological_analyzers(text):
    """
    2 & 3: Extract POS tags and run Porter, Snowball, Lancaster,
    and WordNet on the same text.

    text: Input text to analyze.

    Returns => list[dict[str, str]]: List of comparison records for each token.
    """
    # Tokenize and keep alphanumeric words
    raw_tokens = [token for token in word_tokenize(text) if token.isalnum()]

    # Generate POS tags (e.g., NN, VBG, VBD) for all tokens at once
    pos_tagged_tokens = nltk.pos_tag(raw_tokens)

    # Initialize stemmers and lemmatizer
    porter = PorterStemmer()
    snowball = SnowballStemmer("english")
    lancaster = LancasterStemmer()
    lemmatizer = WordNetLemmatizer()

    comparison_results = []

    for token, pos_tag in pos_tagged_tokens:
        lower_token = token.lower()
        wn_pos = get_wordnet_pos(pos_tag)

        comparison_results.append(
            {
                "token": token,
                "pos_tag": pos_tag,
                "porter": porter.stem(lower_token),
                "snowball": snowball.stem(lower_token),
                "lancaster": lancaster.stem(lower_token),
                "wordnet": lemmatizer.lemmatize(lower_token, pos=wn_pos),
            }
        )

    return comparison_results


def print_comparison_table(results):
    """
    Print a clean, aligned comparison table of POS tags, stemmers, and WordNet.

    results (list[dict[str, str]]): Processed token records.
    """
    header = (
        f"{'Original Token':<16} | {'POS':<6} | {'Porter':<14} | "
        f"{'Snowball':<14} | {'Lancaster':<14} | {'WordNet':<14}"
    )
    separator = "-" * len(header)

    print("\n" + separator)
    print(header)
    print(separator)

    for res in results:
        print(
            f"{res['token']:<16} | {res['pos_tag']:<6} | {res['porter']:<14} | "
            f"{res['snowball']:<14} | {res['lancaster']:<14} | {res['wordnet']:<14}"
        )

    print(separator + "\n")


if __name__ == "__main__":
    # setup_nltk_resources()

    # Define file paths for Task 1
    source_file = Path("cleaned_tech_doc.txt")
    stemmed_file = Path("tech_doc_stemmed.txt")

    # Read from file, stem tokens, and write to a new file
    stem_file_to_file(source_file, stemmed_file)
    print(f"[ 1 ] Stemmed output saved to '{stemmed_file}':")
    print(stemmed_file.read_text(encoding="utf-8"))

    # Read text content directly from 'cleaned_tech_doc.txt'
    document_text = source_file.read_text(encoding="utf-8")

    # POS tagging and 4-way comparison in one table
    print("[ 2 & 3 ] POS Tagging & Morphological Comparison Table:")
    analysis_data = compare_morphological_analyzers(document_text)
    print_comparison_table(analysis_data)
