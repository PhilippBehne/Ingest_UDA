import re

GLYPH_PATTERNS = [
    (re.compile(r'/zero\.tnum'),  '0'),
    (re.compile(r'/one\.tnum'),   '1'),
    (re.compile(r'/two\.tnum'),   '2'),
    (re.compile(r'/three\.tnum'), '3'),
    (re.compile(r'/four\.tnum'),  '4'),
    (re.compile(r'/five\.tnum'),  '5'),
    (re.compile(r'/six\.tnum'),   '6'),
    (re.compile(r'/seven\.tnum'), '7'),
    (re.compile(r'/eight\.tnum'), '8'),
    (re.compile(r'/nine\.tnum'),  '9'),
    (re.compile(r'/dollar\.pl'),  '$'),
    (re.compile(r'/percent'),      '%'),
    (re.compile(r'/([A-Z])\.cap'), lambda m: m.group(1)),
    (re.compile(r'/([a-z])\.lc'),  lambda m: m.group(1)),
    (re.compile(r'glyph<[^>]*>'),  ''),
    (re.compile(r'/[a-z]+\.(lf|sc|smcp|onum|pnum|subs|sups|tnum|pl)'), ''),
    (re.compile(r' *\.{2,}'), ''),   # dot-leader fill characters
    (re.compile('\ufffd'), ''),       # unicode replacement character
]
