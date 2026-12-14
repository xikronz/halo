"""Poems for a page: the three forms asked for, how a reply is read, how its syllables are counted, and what is
sent back to the model when a poem does not hold its form.

  haiku         three lines of 5, 7 and 5 syllables
  tanka         five lines of 5, 7, 5, 7 and 7
  double haiku  two haiku, the second answering the first

Every word of a poem on a page is the model's own (the user, 2026-12-10: "the inkling-2-small still ends up writing
the full poem print"). A reply is read (`read`), measured (`check`) and kept as a candidate; one that is off its
form is also shown back to the model with what is off (`repair_note`), and the model writes it again, the way a
painting is shown back in the rewrite form of the second look.

Syllables are counted from spelling (`span`): a list of words (KNOWN) and rules for the rest. English leaves some
words open (fire, flower, every are said with one syllable more or less), so a word has a lowest and a highest
count, and a line is on its number when the number lies between the line's lowest and highest. A poem holds its
form when its lines are at most SLACK syllables off their numbers in all. A pronouncing dictionary in the CMU
format is used instead of the rules for the words it has, when the file is there: WC_CMUDICT, or
data/cmudict.dict beside this file. It is not in the repo.
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
FORMS = {
    "haiku": dict(lines=(5, 7, 5), says="three lines: the first of 5 syllables, the second of 7, the third of 5"),
    "tanka": dict(lines=(5, 7, 5, 7, 7), says="five lines of 5, 7, 5, 7 and 7 syllables; the last two lines turn from the picture to a thought or a feeling"),
    "double haiku": dict(lines=(5, 7, 5, 5, 7, 5), says="two haiku with an empty line between them, each of three lines of 5, 7 and 5 syllables; the second answers the first"),
}
SLACK = 1  # syllables a poem may be off its form, all its lines together, and still go on a page
LONGEST = 44  # characters in a line: what a page has room for at the size the poem is typed
ASKED = (("double haiku", r"double[\s-]*haikus?|(?:two|2)\s+haikus?|(?:pair|couple)\s+of\s+haikus?|twin\s+haikus?|haiku\s+pair"), ("tanka", r"tankas?"), ("haiku", r"haikus?"))

# Words the rules count wrongly, and words said two ways (lowest, highest).
KNOWN = {
    # said two ways
    "fire": (1, 2), "fires": (1, 2), "tire": (1, 2), "tired": (1, 2), "wire": (1, 2), "wires": (1, 2), "hour": (1, 2), "hours": (1, 2), "our": (1, 2), "ours": (1, 2),
    "flower": (1, 2), "flowers": (1, 2), "power": (1, 2), "tower": (1, 2), "towers": (1, 2), "shower": (1, 2), "showers": (1, 2), "choir": (1, 2), "prayer": (1, 2), "prayers": (1, 2),
    "real": (1, 2), "cruel": (1, 2), "jewel": (1, 2), "jewels": (1, 2), "towel": (1, 2), "towels": (1, 2), "fuel": (1, 2), "duel": (1, 2), "poem": (1, 2), "poems": (1, 2),
    "oil": (1, 2), "soil": (1, 2), "boil": (1, 2), "coil": (1, 2), "foil": (1, 2), "toil": (1, 2), "squirrel": (1, 2), "squirrels": (1, 2), "mirror": (1, 2), "mirrors": (1, 2),
    "every": (2, 3), "evening": (2, 3), "evenings": (2, 3), "different": (2, 3), "family": (2, 3), "favorite": (2, 3), "several": (2, 3), "camera": (2, 3), "chocolate": (2, 3),
    "memory": (2, 3), "history": (2, 3), "mystery": (2, 3), "factory": (2, 3), "victory": (2, 3), "ivory": (2, 3), "natural": (2, 3), "general": (2, 3), "average": (2, 3),
    "separate": (2, 3), "restaurant": (2, 3), "broccoli": (2, 3), "diamond": (2, 3), "diamonds": (2, 3), "violet": (2, 3), "violets": (2, 3), "orange": (1, 2), "oranges": (2, 3),
    "library": (2, 3), "boundary": (2, 3), "caramel": (2, 3), "desire": (2, 3), "entire": (2, 3), "interesting": (3, 4), "comfortable": (3, 4), "vegetable": (3, 4), "vegetables": (3, 4),
    "temperature": (3, 4), "usually": (3, 4), "actually": (3, 4), "february": (3, 4), "beloved": (2, 3), "blessed": (1, 2), "learned": (1, 2), "aged": (1, 2), "winged": (1, 2),
    "toward": (1, 2), "towards": (1, 2), "fiery": (2, 3), "ideal": (2, 3), "theory": (2, 3), "genius": (2, 3), "heaven": (1, 2), "seven": (1, 2), "given": (1, 2), "even": (1, 2),
    "lightning": (2, 3), "wandering": (2, 3), "glistening": (2, 3), "listening": (2, 3), "opening": (2, 3), "gathering": (2, 3), "flowering": (2, 3), "shivering": (2, 3), "whispering": (2, 3),
    "traveler": (2, 3), "bakery": (2, 3), "nursery": (2, 3), "scenery": (2, 3), "grocery": (2, 3), "celery": (2, 3), "raspberry": (2, 3), "raspberries": (2, 3),
    # an e or a vowel pair the rules misread
    "wild": 1, "child": 1, "mild": 1, "world": 1, "isle": 1, "isles": 1, "aisle": 1, "aisles": 1, "once": 1, "one": 1, "ones": 1, "eye": 1, "eyes": 1, "eyed": 1, "queue": 1,
    "the": 1, "he": 1, "she": 1, "we": 1, "me": 1, "be": 1, "suave": 1, "priest": 1, "moved": 1, "loved": 1, "lived": 1, "used": 1, "sure": 1, "pure": 1,
    "quiet": 2, "quietly": 3, "diet": 2, "lion": 2, "lions": 2, "riot": 2, "science": 2, "giant": 2, "giants": 2, "client": 2, "dial": 2, "poet": 2, "poets": 2, "poetry": 3,
    "idea": 3, "ideas": 3, "area": 3, "really": 2, "create": 2, "created": 3, "being": 2, "seeing": 2, "doing": 2, "going": 2, "people": 2, "peoples": 2, "leopard": 2,
    "beautiful": 3, "beauty": 2, "bicycle": 3, "bicycles": 3, "ruin": 2, "ruins": 2, "fluid": 2, "duet": 2, "fluent": 2, "genuine": 3, "museum": 3, "reunion": 3, "persuade": 2,
    "theater": 3, "theatre": 3, "reality": 4, "meander": 3, "meanders": 3, "cereal": 3, "oleander": 4, "linear": 3, "nuclear": 3, "react": 2, "society": 4, "variety": 4,
    "anxiety": 4, "alien": 3, "audience": 3, "experience": 4, "obedient": 4, "orient": 3, "flier": 2, "drier": 2, "pliers": 2, "skier": 2, "crier": 2,
    "soldier": 2, "soldiers": 2, "frontier": 2, "cashier": 2, "glacier": 2, "premier": 2, "chandelier": 3, "righteous": 2, "argue": 2, "argued": 2, "dandelion": 4, "dandelions": 4,
    "naked": 2, "wicked": 2, "crooked": 2, "ragged": 2, "rugged": 2, "jagged": 2, "sacred": 2, "hundred": 2, "kindred": 2, "hatred": 2, "dogged": 2,
    "anyone": 3, "anything": 3, "anywhere": 3, "anybody": 4, "everyone": 3, "everybody": 4, "everything": 3, "everywhere": 3, "everyday": 3, "someone": 2, "somebody": 3,
    "something": 2, "sometimes": 2, "sometime": 2, "somewhere": 2, "somehow": 2, "somewhat": 2, "elsewhere": 2, "therefore": 2, "nobody": 3, "nineteen": 2, "ninety": 2,
    "vineyard": 2, "vineyards": 2, "graveyard": 2, "eyelid": 2, "eyelids": 2, "eyebrow": 2, "eyebrows": 2, "eyelash": 2, "eyelashes": 3,
    # two words written as one, the first ending in a silent e
    "grapevine": 2, "pinecone": 2, "pinecones": 2, "lifetime": 2, "firefly": 2, "fireflies": 2, "fireplace": 2, "firewood": 2, "fireside": 2, "rosebud": 2, "rosebuds": 2,
    "rosehip": 2, "rosehips": 2, "barefoot": 2, "hometown": 2, "gatepost": 2, "driveway": 2, "homework": 2, "homesick": 2, "homemade": 2, "homeland": 2, "homestead": 2,
    "lakeside": 2, "lakeshore": 2, "gateway": 2, "sideways": 2, "sidewalk": 2, "baseball": 2, "clothesline": 2, "shoreline": 2, "lifelong": 2, "wholesome": 2, "lonesome": 2,
    "awesome": 2, "whitewashed": 2, "household": 2, "moreover": 3, "wavelength": 2, "bluebell": 2, "bluebells": 2, "stovetop": 2, "placemat": 2, "notebook": 2, "notebooks": 2,
    "limestone": 2, "milestone": 2, "tombstone": 2, "cobblestone": 3, "cobblestones": 3, "applesauce": 3, "storefront": 2, "forehead": 2, "foreground": 2, "timetable": 3, "timetables": 3,
    # -ment after a silent e, and -ement said as a syllable
    "pavement": 2, "basement": 2, "element": 3, "elements": 3, "implement": 3, "supplement": 3, "complement": 3, "tenement": 3, "settlement": 3,
    # fruit and such, checked by hand
    "persimmon": 3, "persimmons": 3, "dragonfly": 3, "butterfly": 3, "strawberry": 3, "strawberries": 3, "blueberry": 3, "blueberries": 3, "watermelon": 4, "apricot": 3,
    "apricots": 3, "tangerine": 3, "clementine": 3, "pomegranate": 4, "guava": 2, "guavas": 2, "papaya": 3, "mango": 2, "mangoes": 2, "avocado": 4, "tomato": 3, "tomatoes": 3,
    "potato": 3, "potatoes": 3, "peony": 3, "peonies": 3, "magnolia": (3, 4), "camellia": (3, 4), "dahlia": 2, "wisteria": 4, "hydrangea": (3, 4), "chrysanthemum": 4,
    "anemone": 4, "anemones": 4, "whoever": 3, "cicada": 3, "cicadas": 3, "sparrow": 2, "swallow": 2, "heron": 2, "bamboo": 2, "plum": 1, "quince": 1, "lychee": 2, "kiwi": 2, "yuzu": 2, "yuja": 2,
    # a last e that is said, an e inside that is not, vowels said apart, short forms
    "maybe": 2, "recipe": 3, "recipes": 3, "cafe": 2, "cafes": 2, "acre": 2, "acres": 2, "bracelet": 2, "bracelets": 2, "safety": 2, "rosemary": 3,
    "hyacinth": 3, "hyacinths": 3, "aches": 1, "wretched": 2, "argues": 2, "creates": 2, "creating": 3, "creation": 3, "creative": 3, "poetic": 3,
    "quieter": 3, "quietest": 3, "ruined": 2, "ruining": 3, "scientist": 3, "scientists": 3, "wednesday": 2, "business": 2, "eyesight": 2, "eyeball": 2,
    "vaseline": 3, "tv": 2, "mr": 2, "mrs": 2, "dr": 2, "ok": 2,
}
_BOOK = None  # the pronouncing dictionary, read once: word -> (lowest, highest)


def _book():
    global _BOOK
    if _BOOK is None:
        _BOOK = {}
        path = os.environ.get("WC_CMUDICT") or os.path.join(HERE, "data", "cmudict.dict")
        if os.path.exists(path):
            for line in open(path, encoding="latin-1"):
                if not line.strip() or line.startswith(";;;"):
                    continue
                word, *sounds = line.split("#")[0].split()
                word = re.sub(r"\(\d+\)$", "", word.lower())
                n = sum(sound[-1].isdigit() for sound in sounds)
                if n:
                    low, high = _BOOK.get(word, (n, n))
                    _BOOK[word] = (min(low, n), max(high, n))
    return _BOOK


# letters that stand for one sound where the rule for vowels said apart would count two
_ONE_SOUND = re.compile(r"tion|sion|cion|gion|shion|cial|tial|cious|tious|gious|xious|geous|qu[aeio]|gu[aei]|geon|cheon|nion|nior|vior|llion|ilion|llia|iage")
_APART = re.compile(r"ia|io|iu|eo|ua|uo|ii")

# the second half of a word written as one, after a first half that ends in a silent e: horseback, houseplant
_SECOND = (
    "backs?|balls?|bergs?|berry|berries|birds?|boards?|boats?|books?|box|boxes|cakes?|coats?|crows?|days?|fish|fly|flies|free|fruits?|grown|hogs?|hold|hood|"
    "houses?|lands?|lights?|like|lines?|liness|lihood|made|man|men|mates?|pans?|places?|plants?|posts?|rooms?|shoes?|ships?|sides?|sick|some|stones?|"
    "times?|tops?|towns?|walks?|wards?|wash|ways?|wife|woods?|works?|worn"
)


def _rule(word):
    """Syllables of a word from its spelling: its groups of vowels, less the silent ones, plus the pairs said apart."""
    n = len(re.findall(r"[aeiouy]+", word))
    if n == 0:
        return 1  # hmm, shh
    if re.search(r"(?:que|gue)s?$", word):
        n -= 1 if n > 1 else 0  # unique, tongue, vague
    elif word.endswith("e") and n > 1:
        if word[-2] in "aeiouy" or (word.endswith("le") and len(word) > 2 and word[-3] not in "aeiouy"):
            pass  # coffee, value; table, apple (the l carries a syllable)
        else:
            n -= 1  # stone, ripe, whale, minute
    elif word.endswith("es") and n > 1 and len(word) > 3:
        if word[-3] in "aeiouy" or re.search(r"(?:s|x|z|ch|sh|c|g)es$", word) or (word[-3] == "l" and word[-4] not in "aeiouy"):
            pass  # trees, skies; roses, peaches, bridges; apples
        else:
            n -= 1  # stones, leaves, whales
    elif word.endswith("ed") and n > 1 and len(word) > 3:
        if word[-3] in "aeiouytd" or (word[-3] == "l" and word[-4] not in "aeiouylrw"):
            pass  # hurried, freed; wanted, folded; tumbled, settled
        else:
            n -= 1  # walked, turned, called, curled
    quiet = re.search(r"[aeiouy]([^aeiouy]+)e(?:ly|ful|fully|less|ment|ments|ness|" + _SECOND + r")$", word)
    if quiet and not re.search(r"[^aeiouylrw]l$", quiet.group(1)):
        n -= 1  # lonely, careful, movement; not gentleness
    n += len(_APART.findall(_ONE_SOUND.sub("_", word)))  # piano, lion, video, actual; not nation, special, quality
    n += len(re.findall(r"[aeiou]y[aeiou]", re.sub(r"(?<=[aeiou])y(?:ed|es|e)$", "", word)))  # player, royal, beyond; not played
    if re.search(r"[^aeiou]ying$", word) or re.search(r"[aeou]ing$", word):
        n += 1  # flying, carrying; seeing, echoing
    if len(word) > 5 and re.search(r"[^aeiouy](?:ier|iest)$", word):
        n += 1  # happier, earliest
    if re.search(r"(?:sm|thm)s?$", word):
        n += 1  # prism, rhythm
    return max(1, n)


_SHORT = ("ca", "wo", "do", "are", "were", "ai", "sha")  # can't, won't, don't, aren't, weren't, ain't, shan't add no syllable; didn't, wasn't add one


def span(word):
    """(lowest, highest) number of syllables a word is said with."""
    word = re.sub(r"[^a-z']", "", word.lower().replace("’", "'")).strip("'")
    if not word:
        return (0, 0)
    found = KNOWN.get(word) or _book().get(word)
    if not found and word.endswith("s") and KNOWN.get(word[:-1]):  # the plural of a known word: areas, sidewalks; sciences one more
        found = KNOWN[word[:-1]] if isinstance(KNOWN[word[:-1]], tuple) else (KNOWN[word[:-1]],) * 2
        found = tuple(n + bool(re.search(r"[cgsz]e$", word[:-1])) for n in found)
    if found:
        return found if isinstance(found, tuple) else (found, found)
    if word.endswith("n't"):
        if word[:-3] in _SHORT:
            return (1, 1)
        low, high = span(word[:-3])
        return (low + 1, high + 1)
    for tail in ("'ll", "'ve", "'re", "'d", "'m", "'s"):
        if word.endswith(tail):
            base = word[: -len(tail)]
            low, high = span(base)
            more = 0
            if tail == "'s" and re.search(r"(?:s|x|z|ch|sh|ce|ge|se|ze)$", base):
                more = 1  # the rose's, the peach's
            elif tail in ("'ll", "'ve") and base[-1:] not in "aeiouy":
                more = 1  # it'll, would've; not we'll, I've
            elif tail == "'d" and base[-1:] in "td":
                more = 1  # it'd, that'd; not I'd
            return (low + more, high + more)
    n = _rule(word.replace("'", ""))
    return (n, n)


def syllables(word):
    """The lowest number of syllables a word is said with."""
    return span(word)[0]


def line_span(line):
    """(lowest, highest) number of syllables in a line. A number written in figures counts as nothing: `check`
    refuses a line that has one."""
    spans = [span(word) for word in re.findall(r"[A-Za-z']+", line.replace("-", " ").replace("’", "'"))]
    return sum(low for low, _ in spans), sum(high for _, high in spans)


def count(line, want=None):
    """The syllables of a line: of the ways it can be said, the one nearest `want`; its lowest count without one."""
    low, high = line_span(line)
    return low if want is None else min(max(want, low), high)


_PLAIN = {"‘": "'", "’": "'", "“": '"', "”": '"', "—": " - ", "–": "-", "…": "...", " ": " ", "‐": "-", "‑": "-", "　": " "}


def plain(text):
    """The characters a typewriter has: curly quotes, long dashes and the ellipsis sign become their typed forms."""
    for odd, typed in _PLAIN.items():
        text = text.replace(odd, typed)
    return text


_VERB = r"(?:(?:can|could|would) you\s+)?(?:please\s+)?(?:(?:write|compose|make|give|paint|draw|do)\s+)?(?:(?:me|us)\s+)?(?:(?:an?|some|the|one)\s+)?(?:(?:short|brisk|little|small|new)\s+)?(?:(?:poems?|verses?|pages?)\b\s*)?"
_ABOUT = r"[\s:;,.\-]*(?:please\b[\s:;,.\-]*)?(?:(?:that|which) (?:is|are)\s+)?(?:(?:about|on|of|for|regarding|around)\b)?[\s:;,\-]*"


def form_of(ask):
    """(form, what the poem is about) from the user's ask: "a tanka on the first frost" -> ("tanka", "the first
    frost"). Without a form named it is a haiku."""
    text = " ".join(plain(ask).strip().split())
    for name, pattern in ASKED:
        found = re.search(rf"\b(?:{pattern})\b", text, re.I)
        if found:
            after, before = text[found.end() :], text[: found.start()]
            about = re.sub("^" + _ABOUT, "", after, flags=re.I)
            if not about.strip(" .!?()[]"):  # "summer pears, as a haiku": what stands before the form's name
                about = re.sub(r"[\s,;:]*\b(?:as|in|for|into)\s+(?:an?|the|one)\s*$", "", re.sub("^" + _VERB, "", before, flags=re.I), flags=re.I)
            return name, (about.strip(" .!?\"':;,-()[]") or text)
    about = re.sub("^" + _ABOUT, "", re.sub("^" + _VERB, "", text, flags=re.I), flags=re.I)
    return "haiku", (about.strip(" .!?\"':;,-") or text)


_LEAD = re.compile(r"^\s*(?:[-*•>]+\s*|\(?\d{1,2}[.):](?:\s+|$)|(?:line|haiku|tanka|stanza|verse)\s*(?:\d+\s*[:.)-]|(?:one|two|three|four|five|six|i{1,3})\s*(?:[:)]|-(?![A-Za-z])))\s*|(?:haiku|tanka|stanza)\s*:\s*)", re.I)
_LABEL = re.compile(r"^(?:(?:the\s+)?(?:first|second|next|other)\s+)?(?:haiku|tanka|stanza|poem)\s*(?:\d+|one|two|i{1,3})?\s*[:.]?$", re.I)  # a line that is only a label
_TAIL = re.compile(r"\s*(?:[(\[]\s*\d+(?:\s*syllables?)?(?:\s*,\s*needs\s+\d+)?\s*[)\]]|\s-+\s*\d+(?:\s*syllables?)?)\s*$")  # a count in brackets (also the mending note's own) or after a dash
_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.S)
_TALK = re.compile(r"^(?:here(?:'s| is| are)\b|sure\b|certainly\b|of course\b|okay\b|ok\b|this (?:haiku|tanka|poem)\b|i hope\b|note:|title:|what is off:|syllables?(?:\s+counts?)?\s*:|\(?\d+\s*(?:syllables?|-\s*\d))", re.I)


def read(reply, form):
    """The lines of a reply as a poem of `form`: without a code fence, list marks, labels ("Line 1:", "Second
    haiku:"), quotation marks around a line, emphasis marks outside a word, counts in brackets or after a dash,
    lines of talk before or after it, or a title. A poem written on one line with slashes is split at them. When
    the reply has more lines than the form, talk and a title go only if one cut alone leaves the form's lines;
    otherwise every line stays and `check` refuses the poem. Returns the lines (maybe not the form's number:
    `check` says so)."""
    text = plain(reply).strip()
    fenced = _FENCE.match(text)
    text = fenced.group(1) if fenced else text
    text = re.sub(r"(?<![A-Za-z*_`#])[*_`#]+|[*_`#]+(?![A-Za-z*_`#])", "", text)  # emphasis marks; a mark or a run of marks between two letters stays
    lines = [line.strip() for line in text.splitlines()]
    if sum(bool(line) for line in lines) == 1 and "/" in text:
        lines = [part.strip() for part in re.split(r"\s*/+\s*", text)]
    out = []
    for line in lines:
        line = _TAIL.sub("", _LEAD.sub("", line)).strip()
        if line.count('"') == 1 or (line.count('"') == 2 and line[0] == line[-1] == '"') or not line.strip('"'):
            line = line.strip('"').strip()  # quotation marks around the line; the ones inside it stay
        if line and not _LABEL.match(line):
            out.append(" ".join(line.split()))
    want = len(FORMS[form]["lines"])
    spare = len(out) - want
    talk = lambda row: bool(_TALK.match(row))  # noqa: E731
    if spare > 0:  # talk before the poem, a title over it, talk after it: they go only when one cut alone leaves the form's lines
        title = lambda row: len(row.split()) <= 4 and not re.search(r"[,.;!?]$", row) and row == row.title()  # noqa: E731
        wrap = lambda row: talk(row) or row.endswith(":")  # noqa: E731
        lead = lambda rows: all(wrap(row) for row in rows[1:-1]) and (len(rows) < 2 or wrap(rows[0]) or (title(rows[0]) and wrap(rows[-1]))) and (not rows or wrap(rows[-1]) or title(rows[-1]))  # noqa: E731; one title, before the talk or after it
        cuts = [k for k in range(spare + 1) if lead(out[:k]) and all(talk(row) for row in out[k + want :])]
        if len(cuts) == 1:
            out = out[cuts[0] : cuts[0] + want]
    else:  # no line to spare: a line like talk at either end is taken for talk (the poem is then short); inside the poem it is the poem's, and so is a line that only ends in a colon
        while out and talk(out[0]):
            out = out[1:]
        while out and talk(out[-1]):
            out = out[:-1]
    return out


def check(lines, form, about=None):
    """What is off in a poem: {"ok" (it can go on a page), "off" (syllables off in all, 0 for an exact poem; lower
    is better), "counts", "faults" (what the model is told), "named" (a word of `about` is in it; None without
    `about`)}. A poem that is at most SLACK off in all has no fault for its counts."""
    want = FORMS[form]["lines"]
    counts = [count(line, want[i] if i < len(want) else None) for i, line in enumerate(lines)]
    faults = []
    if len(lines) != len(want):
        faults.append(f"it has {len(lines)} lines and a {form} has {len(want)}")
    loose = sum(abs(c - w) for c, w in zip(counts, want)) > SLACK  # more than SLACK off in the whole poem
    for i, line in enumerate(lines[: len(want)]):
        if loose and counts[i] != want[i]:
            faults.append(f"line {i + 1} has {counts[i]} syllable{'' if counts[i] == 1 else 's'} and needs {want[i]}")
        if len(line) > LONGEST:
            faults.append(f"line {i + 1} is too long to print")
        if re.search(r"\d", line):
            faults.append(f"line {i + 1} has a number in figures: write it in words")
        elif not re.fullmatch(r"[A-Za-z ,.;:!?'\"()-]+", line):
            faults.append(f"line {i + 1} has a character a typewriter does not have")
        talk = re.search(r"\b(?:haiku|tanka|syllables?|stanza|poem)\b", line, re.I)
        if talk:
            faults.append(f'line {i + 1} has the word "{talk.group(0).lower()}": leave it out')
    seen = [re.sub(r"[^a-z ]", "", line.lower()).strip() for line in lines]
    if len(set(seen)) < len(seen):
        faults.append("a line is written twice")
    words = [word for line in seen for word in line.split() if len(word) > 3]
    if words and max(words.count(word) for word in set(words)) > 3:
        faults.append("one word is used more than three times")
    off = sum(abs(c - w) for c, w in zip(counts, want)) + 6 * abs(len(lines) - len(want))
    named = None
    if about:
        keys = [(word[:-1] if word.endswith("s") and len(word) > 4 else word)[:5] for word in re.findall(r"[a-z]{4,}", about.lower()) if word not in ("about", "with", "from", "that", "this", "their", "living", "life")]
        named = any(key in " ".join(seen) for key in keys) if keys else None
    return dict(ok=not faults, off=off, counts=counts, faults=faults, named=named)


def parts(lines, form, rng=None):
    """The poem as it is printed: a list of parts, each a list of lines. A tanka is its upper three lines and its
    lower two; a double haiku is its two haiku; a haiku is one part, or with `rng` about half the time two, cut
    after the line that ends in punctuation (its pause), after the first or second line when none does."""
    if form in ("tanka", "double haiku"):
        return [part for part in (list(lines[:3]), list(lines[3:])) if part]
    if rng is not None and len(lines) == 3 and rng.random() < 0.55:
        stops = [bool(re.search(r"[,;:.!?-]$", line)) for line in lines[:2]]
        cut = 2 if stops[1] and not stops[0] else 1 if stops[0] and not stops[1] else int(rng.integers(1, 3))
        return [list(lines[:cut]), list(lines[cut:])]
    return [list(lines)]


def repair_note(lines, found, form):
    """What the model is shown about a poem that is off its form: each line with its count as measured here, then
    what is off: every line that is off its number, then the other faults. A poem with nothing off gets the
    counted lines alone."""
    want = FORMS[form]["lines"]
    shown = "\n".join(f"{line}   ({found['counts'][i]} syllable{'' if found['counts'][i] == 1 else 's'}{'' if i >= len(want) else f', needs {want[i]}'})" for i, line in enumerate(lines))
    off = [f"line {i + 1} has {found['counts'][i]} syllable{'' if found['counts'][i] == 1 else 's'} and needs {want[i]}" for i in range(min(len(lines), len(want))) if found["counts"][i] != want[i]]
    off += [fault for fault in found["faults"] if not re.search(r" syllables? and needs \d", fault)]  # every line off its number, then the rest
    return f"{shown}\nWhat is off: {'; '.join(off)}." if off else shown
