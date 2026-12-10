"""Build site/entropy/corpus.txt, the English text the n-gram model is primed on.

Slices of public-domain Project Gutenberg books, with the Gutenberg header,
footer and hard line wraps removed so paragraphs look like typed text.
Every other book gets straight quotes. Pride and Prejudice is left out because the page's sample text comes from it.

    python3 tools/build_corpus.py [cache_dir]
"""
import os
import re
import sys
import urllib.request

BOOKS = [1661, 11, 84, 98, 1228, 2701, 345, 174, 5200, 76]
PER_BOOK = 110_000  # characters taken from each book
SKIP = 8_000        # front matter (contents, prefaces) to skip

STRAIGHT = str.maketrans({"\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'"})

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "site", "entropy", "corpus.txt")


def fetch(book, cache):
	path = os.path.join(cache, f"{book}.txt")
	if not os.path.exists(path):
		url = f"https://www.gutenberg.org/cache/epub/{book}/pg{book}.txt"
		with urllib.request.urlopen(url) as r, open(path, "wb") as f:
			f.write(r.read())
	with open(path, encoding="utf-8-sig") as f:
		return f.read()


def clean(text):
	text = text.replace("\r\n", "\n")
	start = re.search(r"\*\*\* ?START OF.*?\*\*\*\n", text)
	end = re.search(r"\*\*\* ?END OF", text)
	text = text[start.end() if start else 0:end.start() if end else None]
	text = text.replace("_", "")
	paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
	return "\n\n".join(p for p in paras if p)


def main():
	cache = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, ".cache")
	os.makedirs(cache, exist_ok=True)
	parts = []
	for i, book in enumerate(BOOKS):
		text = clean(fetch(book, cache))[SKIP:SKIP + PER_BOOK]
		if i % 2:  # typed text mostly has straight quotes, pasted text often curly
			text = text.translate(STRAIGHT)
		# Start and end on paragraph boundaries.
		text = text[text.find("\n\n") + 2:text.rfind("\n\n")]
		parts.append(text)
	with open(OUT, "w", encoding="utf-8") as f:
		f.write("\n\n".join(parts) + "\n")
	print(OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
	main()
