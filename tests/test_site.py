"""Every widget linked from the index exists, and every relative asset a page or
worker loads is in the site."""

import os
import re
import unittest

SITE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site")

# src/href attributes, new Worker("..."), fetch("...") and import ... from "..."
REFS = re.compile(r'''(?:src|href)="([^"]+)"|new Worker\(\s*"([^"]+)"|fetch\(\s*"([^"]+)"|from\s+"([^"]+)"''')


def local_refs(path):
	with open(path, encoding="utf-8") as f:
		text = f.read()
	for m in REFS.finditer(text):
		ref = next(g for g in m.groups() if g)
		if re.match(r"^(https?:|mailto:|#|/)", ref):
			continue
		yield ref.split("#")[0].split("?")[0]


class SiteTest(unittest.TestCase):
	def test_relative_refs_resolve(self):
		checked = 0
		for root, _, files in os.walk(SITE):
			for name in files:
				if not name.endswith((".html", ".js")):
					continue
				path = os.path.join(root, name)
				for ref in local_refs(path):
					target = os.path.normpath(os.path.join(root, ref))
					if ref.endswith("/"):
						target = os.path.join(target, "index.html")
					self.assertTrue(os.path.isfile(target), f"{os.path.relpath(path, SITE)} -> {ref}")
					checked += 1
		self.assertGreater(checked, 0)

	def test_entropy_corpus_present(self):
		# Fetched by ngram-worker.js; the n-gram model is primed on it.
		self.assertGreater(os.path.getsize(os.path.join(SITE, "entropy", "corpus.txt")), 500_000)


if __name__ == "__main__":
	unittest.main()
