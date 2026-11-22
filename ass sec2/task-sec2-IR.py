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


def porter_stemmer(text, output_doc):
    """
    1. Open a .txt file, stem each token using PorterStemmer,
    and save the result to a new file.

    text: Source text from the file.
    output_doc: Target file path for stemmed tokens.
    """

    porter = PorterStemmer()
    stemmed_doc = ""

    tokens = word_tokenize(text)
    # Stem tokens
    stemmed_tokens = [porter.stem(token) for token in tokens]
    if stemmed_tokens:
        stemmed_doc = " ".join(stemmed_tokens)

    output_doc.parent.mkdir(parents=True, exist_ok=True)
    with output_doc.open(mode="w", encoding="utf-8") as outfile:
        outfile.write(stemmed_doc)


def snowball_stemmer(text, output_doc):
    """
    1. Open a .txt file, stem each token using SnowballStemmer,
    and save the result to a new file.

    text: Source text from the file.
    output_doc: Target file path for stemmed tokens.
    """

    snowball = SnowballStemmer("english")
    stemmed_doc = ""

    tokens = word_tokenize(text)
    # Stem tokens
    stemmed_tokens = [snowball.stem(token) for token in tokens]
    if stemmed_tokens:
        stemmed_doc = " ".join(stemmed_tokens)

    output_doc.parent.mkdir(parents=True, exist_ok=True)
    with output_doc.open(mode="w", encoding="utf-8") as outfile:
        outfile.write(stemmed_doc)


def lancaster_stemmer(text, output_doc):
    """
    1. Open a .txt file, stem each token using LancasterStemmer,
    and save the result to a new file.

    text: Source text from the file.
    output_doc: Target file path for stemmed tokens.
    """
    lancaster = LancasterStemmer()
    stemmed_doc = ""

    tokens = word_tokenize(text)
    # Stem tokens
    stemmed_tokens = [lancaster.stem(token) for token in tokens]
    if stemmed_tokens:
        stemmed_doc = " ".join(stemmed_tokens)

    output_doc.parent.mkdir(parents=True, exist_ok=True)
    with output_doc.open(mode="w", encoding="utf-8") as outfile:
        outfile.write(stemmed_doc)


def WordNet_stemmer(text, output_doc):
    """
    1. Open a .txt file, stem each token using WordNetLemmatizer,
    and save the result to a new file.

    text: Source text from the file.
    output_doc: Target file path for stemmed tokens.
    """

    wordnet = WordNetLemmatizer()
    stemmed_doc = ""
    tokens = word_tokenize(text)

    # Generate POS tags (e.g., NN, VBG, VBD) for all tokens at once
    pos_tagged_tokens = nltk.pos_tag(tokens)
    stemmed_tokens = []

    for token, pos_tag in pos_tagged_tokens:
        wn_pos = get_wordnet_pos(pos_tag)
        stemmed_tokens.append(wordnet.lemmatize(token, pos=wn_pos))

    if stemmed_tokens:
        stemmed_doc = " ".join(stemmed_tokens)

    output_doc.parent.mkdir(parents=True, exist_ok=True)
    with output_doc.open(mode="w", encoding="utf-8") as outfile:
        outfile.write(stemmed_doc)


if __name__ == "__main__":
    # setup_nltk_resources()

    # Define file paths for Task 1
    source_file = Path("cleaned_tech_doc.txt")
    if not source_file.exists():
        raise FileNotFoundError(f"Input file does not exist: {source_file}")
    # Read text content directly from 'cleaned_tech_doc.txt'
    document_text = source_file.read_text(encoding="utf-8")

    porter_stemmed_file = Path("tech_doc_porter_stemmed.txt")
    snowball_stemmed_file = Path("tech_doc_snowball_stemmed.txt")
    lancaster_stemmed_file = Path("tech_doc_lancaster_stemmed.txt")
    WordNet_stemmed_file = Path("tech_doc_WordNet_stemmed.txt")

    # Read from file, stem tokens by PorterStemmer, and write to a new file
    porter_stemmer(document_text, porter_stemmed_file)
    print(f"1 porter stemmer: Stemmed output saved to '{porter_stemmed_file}':")
    print(porter_stemmed_file.read_text(encoding="utf-8"))

    # Read from file, stem tokens by SnowballStemmer, and write to a new file
    snowball_stemmer(document_text, snowball_stemmed_file)
    print(f"1 snowball stemmer: Stemmed output saved to '{snowball_stemmed_file}':")
    print(snowball_stemmed_file.read_text(encoding="utf-8"))

    # Read from file, stem tokens by LancasterStemmer, and write to a new file
    lancaster_stemmer(document_text, lancaster_stemmed_file)
    print(f"1 lancaster stemmer: Stemmed output saved to '{lancaster_stemmed_file}':")
    print(lancaster_stemmed_file.read_text(encoding="utf-8"))

    # Read from file, stem tokens by WordNetLemmatizer, and write to a new file
    WordNet_stemmer(document_text, WordNet_stemmed_file)
    print(f"1  WordNet stemmer: Stemmed output saved to '{WordNet_stemmed_file}':")
    print(WordNet_stemmed_file.read_text(encoding="utf-8"))
