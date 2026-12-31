# matrix_bench corpus (fixed, ~400 KB, never cyclic)

Natural text for the speed bench: random-word text kills speculative decoding and cyclic text routes MoE experts differently, so both understate real chat / code speed.

- `prose.txt` (~275 KB): whole paragraphs (250-1800 chars) taken evenly from the bodies of five public-domain novels (Project Gutenberg, headers and licence text removed): Pride and Prejudice (Austen), Moby Dick (Melville), The Adventures of Sherlock Holmes (Doyle), A Tale of Two Cities (Dickens), Frankenstein (Shelley). Public domain in the US.
- `code.txt` (~118 KB): ~120 top-level functions / classes (300-3000 chars) of the Python standard library (difflib, textwrap, fractions, statistics, heapq, bisect, shlex, csv, configparser, argparse, json.decoder, zipfile, pprint), shuffled once with seed 0. Licence: Python Software Foundation License 2.0 (permissive; copyright of the Python Software Foundation and the module authors).

Units are separated by a line holding only a form feed. The bench shuffles the units with a fixed seed (same text every run) and never repeats one; if a context needs more text than the file holds the cell says so (`--corpus-dir DIR` points to a larger corpus with the same two file names).

`prose_more.txt` (~490 KB, same five books, paragraphs not in `prose.txt`) extends the prose to ~760 KB so a true-max run (131K tokens) never repeats a paragraph. It is read after `prose.txt`: the text of any shorter context is unchanged. Beyond the corpus the bench starts a new pass (all units reshuffled with another seed: no window of units repeats; single paragraphs come back); the JSON stores `corpus_passes`. A paragraph printed twice by a book is kept once.
