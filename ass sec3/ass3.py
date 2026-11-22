import requests
import time

from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

BASE_URL = "https://text.npr.org/"

HEADERS = {"User-Agent": "LearningCrawler/1.0 (educational project)"}

MAX_ARTICLES = 5

# NPR article URLs use this pattern
# Change it to "/read/" for a website using that URL pattern.
ARTICLE_MARKER = "/nx-s1-"


# 1. Fetch and parse a page
def get_soup(url):

    response = requests.get(url, headers=HEADERS, timeout=15)

    response.raise_for_status()

    return BeautifulSoup(response.text, "html.parser")


# 2. Collect unique article links
def filter_article_links(soup):

    article_links = []
    seen = set()

    for link in soup.select("ul li a[href]"):

        href = link.get("href", "").strip()

        if not href:
            continue

        full_url = urljoin(BASE_URL, href)
        parsed_url = urlparse(full_url)

        # Keep only article links from the same website
        if (
            parsed_url.netloc == urlparse(BASE_URL).netloc
            and ARTICLE_MARKER in parsed_url.path
        ):

            if full_url not in seen:
                seen.add(full_url)
                article_links.append(full_url)

    return article_links


# 3. Extract article and count words
def extract_article(article_url):

    soup = get_soup(article_url)

    title_tag = soup.find("h1")

    if title_tag is None:
        return None

    title = title_tag.get_text(" ", strip=True)

    # Find the article content container
    container = soup.find("article") or soup.find("main") or soup.body or soup

    paragraphs = [
        p.get_text(" ", strip=True)
        for p in container.find_all("p")
        if p.get_text(strip=True)
    ]

    article_text = " ".join(paragraphs)

    return {
        "title": title,
        "paragraphs": paragraphs,
        "word_count": len(article_text.split()),
    }


# 4. Main crawler
def main():

    try:

        homepage_soup = get_soup(BASE_URL)

    except requests.exceptions.RequestException as e:

        print(f"Homepage Request Error: {e}")
        return

    # Collect links wit filter
    article_urls = filter_article_links(homepage_soup)

    print(f"Unique articles found: {len(article_urls)}")

    if not article_urls:
        print("No matching article links found.")
        return

    sample_printed = False

    # Crawl articles
    for article_url in article_urls[:MAX_ARTICLES]:

        # Be polite to the website
        time.sleep(1)

        try:

            article = extract_article(article_url)

            if article is None:
                print(f"Article extraction failed: {article_url}")
                continue

            # Print first article's title and first 3 paragraphs
            if not sample_printed:

                print("\nArticle Title:")
                print(article["title"])

                for index, paragraph in enumerate(article["paragraphs"][:3], start=1):

                    print(f"\nParagraph {index}:")
                    print(paragraph)

                sample_printed = True

            # Print word count for every article
            print("\n-------------------------")
            print("Title:", article["title"])
            print("Word Count:", article["word_count"])

        except requests.exceptions.RequestException as e:

            print(f"Request Error: {e}")

        except Exception as e:

            print(f"Unexpected Error: {e}")


if __name__ == "__main__":
    main()
