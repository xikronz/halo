"""The stages around inkling-2-small that turn one ask into one page (the user, 2026-12-10).

    ask -> card -> views -> poem -> paintings -> scores -> page

  ask        "haiku about summer pears, youth and rural living"
  card       the model picks one of six kinds of page (leaf.layout.KINDS), names what is painted, and may choose
             the paper and the small things on it. The harness draws whatever the card leaves out.
  views      every thing named is looked up (`look_up`): a reference painting, and the model is shown it and asked
             as in stage 1; or a stored fuller request (things_views.json), the words stage 3 trained on; or
             neither, and then the model writes the fuller request itself in the form of the stored ones.
  poem       the model writes candidates. Each is read and measured (verse.py); those off their form are shown
             back with what is off and written again, up to MEND_ROUNDS times.
  paintings  K tries of each thing; K_ONE of the one thing of a stack, scatter or plate page.
  scores     the judge's rating picks the tries of each thing: the best one, or for a stack or scatter page the
             best four and, if the judge did not dislike it, the fifth (`pick`); a stack shows three or four of them.
  page       leaf.layout.plan and leaf.page.compose.

This file needs no GPU (numpy; leaf.layout brings Pillow and scipy): what a stage asks, how a reply is read, what
is decided from the replies.
scripts/poem_sample.py runs the requests on the GPUs and scripts/poem_page.py scores and composes.
The model writes every word of the poem. The judge only scores. Text stages run on the model as released (before
the painting adapter is restored): the tuned adapters almost never write words.

Both ranks of a sampling job run the functions here on the same replies and must decide the same, so nothing
here depends on the order of a set or on hash(): names are sorted and seeds come from `seed_of`.
"""

import hashlib
import json
import os
import re

import numpy as np

import common
import verse
from leaf import layout
from leaf.paper import STOCKS
from leaf.typed import INKS

KINDS = layout.KINDS
ONE = tuple(kind for kind in KINDS if KINDS[kind]["cast"] == "one")
SEVERAL = tuple(kind for kind in KINDS if KINDS[kind]["cast"] == "several")
SAYS = {
    "specimen": "two to four different objects spread over a tall sheet, the poem typed in the gaps between them",
    "album": "two to four different objects gathered in one group on a wide sheet, the poem in a corner beside a red seal",
    "cover": "three or four different objects cut off by the edges of the sheet, the poem small in the middle",
    "stack": "one object painted three or four times, large, piled down or across the sheet, each turned half round from the one before it, the poem typed beside the pile or set over a block of colour",
    "scatter": "one object painted many times and tumbled over the sheet or gathered in one corner, the poem typed in a clearing or set over a block of colour",
    "plate": "one object painted once, large, the poem in capitals across it or on slips of paper laid over it",
}
ZONES = {"upper left": (0.27, 0.22), "upper right": (0.73, 0.22), "lower left": (0.27, 0.78), "lower right": (0.73, 0.78), "middle": (0.5, 0.52)}

N_CARD = int(os.environ.get("WC_PAGE_CARDS") or 6)  # cards sampled for an ask; `settle_card` says which is the page's
N_VIEW = int(os.environ.get("WC_PAGE_VIEWS") or 4)  # fuller requests sampled for a thing nobody has described
N_POEM = int(os.environ.get("WC_PAGE_POEMS") or 12)  # poems sampled for an ask
ENOUGH = int(os.environ.get("WC_PAGE_ENOUGH") or 3)  # mending stops once this many poems hold their form exactly
MEND_ROUNDS = int(os.environ.get("WC_PAGE_MEND_ROUNDS") or 2)
MEND_FROM, MEND_N = 4, 2  # drafts shown back for an ask in a round, and rewrites sampled of each
K = int(os.environ.get("WC_K") or 6)  # tries of a thing (the user: "samples 6 drawings per prompt")
K_ONE = int(os.environ.get("WC_K_ONE") or 8)  # tries of the one thing of a stack, scatter or plate page ("1 object but sampled 8 times")
TOP, MID_FLOOR = 4, -0.5  # a stack or scatter page shows the best TOP tries and one more if the judge did not dislike it
FEW = int(os.environ.get("WC_PAGE_FEW") or 3)  # a thing with fewer painted tries than this is sampled once more
REF_FORM = os.environ.get("WC_PAGE_REF_FORM") or "copy"  # a thing with a reference painting: "copy" (stage 1's request: the picture is shown beside its caption) or "view" (no picture: the thing's stored fuller request, else the reference's caption, in stage 3's sentence)
REF_EACH = os.environ.get("WC_PAGE_REF_EACH", "0") == "1"  # 1: the tries of a thing with several references each take another, in an order drawn at random, none twice until all are used (2026-12-14, the user: "randomly select the reference if there are multiple references for a single item")
STEPS = dict(card=72, view=64, poem={"haiku": 56, "tanka": 88, "double haiku": 104})
DUMMY_ASK = "a haiku about a red balloon"


def seed_of(*parts):
    """A whole number from the parts, the same in every process: Python's hash() of a string changes from one
    process to the next."""
    return int(hashlib.sha1("\x1f".join(str(part) for part in parts).encode()).hexdigest()[:12], 16)


# ---- what is known: reference paintings and stored fuller requests ----

_SOFT = set(
    "red green blue pink purple yellow white black brown grey gray golden gold silver pale lavender terracotta striped dotted patterned vintage pastel "
    "small little big tiny large ripe fresh old new young wild sweet sour dried summer winter spring autumn fall morning evening night ribbon single whole lone last first".split()
)  # words that do not change which thing it is
_PART = {"half", "slice", "pair", "piece", "bunch", "sprig", "handful", "string", "branch"}
_STOP = {"a", "an", "the", "of", "some", "one", "two", "three", "few", "my", "our", "her", "his", "their"}
_LINK = {"with", "in", "on", "and", "under", "beside", "cut"}  # what follows is not the thing itself
_SPLIT = {"houseplant": "house plant", "bowtie": "bow tie", "teacup": "tea cup", "bunny": "rabbit", "kitten": "cat", "puppy": "dog", "mug": "cup"}
_SINGULAR = {"cookies": "cookie", "movies": "movie", "pies": "pie", "ties": "tie", "bowties": "bowtie", "beanies": "beanie", "leaves": "leaf", "knives": "knife", "loaves": "loaf", "shelves": "shelf", "wolves": "wolf", "halves": "half", "shoes": "shoe", "toes": "toe", "canoes": "canoe", "buses": "bus", "geese": "goose", "mice": "mouse", "feet": "foot", "teeth": "tooth"}


def singular(word):
    if word in _SINGULAR:
        return _SINGULAR[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"  # cherries
    if word.endswith(("sses", "xes", "ches", "shes", "oes")):
        return word[:-2]  # glasses, boxes, peaches, tomatoes
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]  # pears, roses, grapes
    return word


def _shape(name):
    """(the words that say which thing it is, its head word): "blue potted plant" -> ({"plant", "potted"}, "plant"),
    "pair of cherries" -> ({"cherry"}, "cherry"), "pear with bow" -> ({"bow", "pear"}, "pear")."""
    text = " ".join(_SPLIT.get(word, word) for word in re.findall(r"[a-z]+", name.lower()))
    words = [singular(word) for word in text.split() if word not in _STOP]
    words = " ".join(_SPLIT.get(word, word) for word in words).split()  # "teacups" -> "teacup" -> "tea", "cup"
    core = words
    for i, word in enumerate(words):
        if word in _LINK and i > 0:
            core = words[:i]
            break
    solid = [word for word in core if word not in _PART and word not in _SOFT] or [word for word in core if word not in _PART] or core
    head = solid[-1] if solid else ""
    kept = frozenset(word for word in words if word not in _LINK and (word == head or (word not in _SOFT and word not in _PART)))
    return kept, head


_KNOWN = None


def known():
    """{"refs": label -> its references (name, caption, shown: the picture's path), "views": thing -> its fuller
    requests, "ref_shapes" and "view_shapes": the shape of each label and thing, "heads": the head words of the
    reference labels and of common.THINGS}, labels and things sorted."""
    global _KNOWN
    if _KNOWN is None:
        refs = {}
        for ref in common.references():
            refs.setdefault(ref["thing"], []).append(dict(name=ref["name"], caption=common.caption(ref), shown=ref["shown"]))
        views = json.load(open(os.path.join(common.HERE, "things_views.json")))
        _KNOWN = dict(refs={label: refs[label] for label in sorted(refs)}, views={thing: views[thing] for thing in sorted(views)})
        _KNOWN["ref_shapes"] = {label: _shape(label) for label in _KNOWN["refs"]}
        _KNOWN["view_shapes"] = {thing: _shape(thing) for thing in _KNOWN["views"]}
        _KNOWN["heads"] = frozenset(head for _, head in _KNOWN["ref_shapes"].values()) | frozenset(_shape(thing)[1] for thing in common.THINGS)
    return _KNOWN


def look_up(name, kinds=("reference", "view")):
    """What is known of a thing the model named. In this order: a reference of exactly that thing; a reference of
    a kind of it ("jar" -> "pink lidded jar"); a stored fuller request for exactly it; nothing. A stored request is
    never taken for a kind of the thing: "balloon" is not "hot air balloon", "saucer" is not "flying saucer".
    Words that do not change the thing (colours, sizes, seasons) are not compared: "summer pear" is "pear" and "bow"
    is "purple bow".
    A reference of a kind of the thing can show another object: "strawberry leaf" for "leaf", "apple candle" for
    "candle". Such a label holds, outside the name's words, the head word of another reference label or of one of
    common.THINGS. It is passed over when there is something plainer: references of a kind of the thing without
    such a word (only those are used: "cake" -> "birthday cake", and "cherry cake" is left out), else a stored
    request for exactly the name ("leaf", "autumn leaves" -> the stored "leaf"). With neither it is used.
    `kinds`: which of the two stores are searched.
    Returns {"source": "reference", "label" (None when several labels fit), "labels", "refs": [..]} |
    {"source": "view", "key", "texts"} | {"source": "new"}."""
    book = known()
    words, head = _shape(name)
    if not words:
        return dict(source="new")
    stored = dict(source="new")
    if "view" in kinds:
        found = [thing for thing, (theirs, _) in book["view_shapes"].items() if theirs == words]
        if found:
            said = {singular(word) for word in name.lower().split()}
            key = min(found, key=lambda thing: (-len({singular(word) for word in thing.split()} & said), len(thing), thing))  # of stored things with one shape, the one named: "mug" before "cup", "slice of watermelon" before "watermelon"
            stored = dict(source="view", key=key, texts=list(book["views"][key]))
    if "reference" in kinds:
        found = [label for label, (theirs, _) in book["ref_shapes"].items() if theirs == words]
        if not found:  # references of a kind of the thing
            found = [label for label, (theirs, their_head) in book["ref_shapes"].items() if their_head == head and words < theirs]
            plain = [label for label in found if not ({singular(word) for word in re.findall(r"[a-z]+", label.lower())} - words) & book["heads"]]  # the label's words as written: "houseplant" holds no "house"
            if plain:
                found = plain
            elif stored["source"] == "view":
                found = []
        if len(found) > 1:  # of several labels, those the name says all of: "purple grapes" is not "green grapes", "cherries" not "pink cherry" (2026-12-13)
            found = [label for label in found if _words(label) <= _words(name)] or found
        if found:
            return dict(source="reference", label=found[0] if len(found) == 1 else None, labels=found, refs=[ref for label in found for ref in book["refs"][label]])
    return stored


def _words(text):
    """The words of `text` as _shape reads them, colours and other soft words kept: made singular and split
    ("pink bunny" -> {"pink", "rabbit"}, "terracotta houseplant" -> {"terracotta", "house", "plant"}), without _STOP."""
    out = set()
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _STOP:
            continue
        for part in _SPLIT.get(word, word).split():
            out.update(singular(piece) for piece in _SPLIT.get(singular(part), singular(part)).split())
    return out


# ---- the card: what kind of page, what is painted ----

CARD_EXAMPLES = (  # (ask, card): every request shows two, one for a page of several things and one for a page of one thing
    ("a haiku about the night train", "page specimen\npaint alarm clock\npaint teacup\npaint sock\npaper speckle\nmarks date number dots"),
    ("a tanka about moving house", "page album\npaint potted plant\npaint mug\npaint book\npaper rice\nmarks date seal"),
    ("a haiku about a kitchen in winter", "page cover\npaint spoon\npaint jam jar\npaint candle\npaint lemon\npaper kraft\nmarks number"),
    ("a tanka about blueberries", "page scatter\npaint blueberry\npaper white\nmarks date stars dots"),
    ("a double haiku about figs on a sill", "page stack\npaint fig\npaper coldpress\nmarks date stamp stars"),
    ("a haiku about one orange", "page plate\npaint orange\npaper speckle\nmarks date number dots"),
)


def card_system(seed):
    """The card request's instructions. The kinds and the two examples are in an order drawn from `seed`, so that
    no kind is always the first one read."""
    rng = np.random.default_rng(seed)
    kinds = [list(KINDS)[i] for i in rng.permutation(len(KINDS))]
    several = [example for example in CARD_EXAMPLES if example[1].split()[1] in SEVERAL]
    one = [example for example in CARD_EXAMPLES if example[1].split()[1] in ONE]
    shown = [several[int(rng.integers(0, len(several)))], one[int(rng.integers(0, len(one)))]]
    if rng.random() < 0.5:
        shown.reverse()
    return (
        "You design one page of a small book of poems. The page carries one short poem and watercolor paintings of single objects. "
        "You do not write the poem here: you choose what kind of page it is and what is painted on it.\n"
        "Kinds of page:\n" + "".join(f"{kind}: {SAYS[kind]}\n" for kind in kinds) + "What is painted: single objects with a clear outline, each named in one to three words (pear, ribbon bow, potted plant). "
        "Something that cannot be painted (youth, longing, a season, a place) becomes an object that stands for it. No scenes, no people, no lettering.\n"
        f"You paint these best, so use them where they fit: {', '.join(common.THINGS)}.\n"
        "Reply with these lines and nothing else:\n"
        "page <kind>\n"
        f"paint <object>   (one line for {', '.join(ONE)}; a line for each object for {', '.join(SEVERAL)})\n"
        f"paper <{' | '.join(STOCKS)}>\n"
        f"marks <any of: {' '.join(layout.MARKS)}>\n" + "".join(f'Example, for "{ask}":\n{card}\n' for ask, card in shown)
    )


def card_messages(ask, seed, filler=0):
    return [{"role": "system", "content": common.FILLER * filler + card_system(seed)}, {"role": "user", "content": [{"type": "text", "text": ask.strip()}]}]


_NOT_A_THING = {"poem", "haiku", "tanka", "page", "paper", "painting", "watercolor", "object", "thing", "kind", "none", "nothing"}
_NO_OBJECT = set("youth childhood love life living time memory memories joy hope silence nostalgia loneliness freedom peace happiness sadness beauty nature countryside weather feeling feelings dream dreams season seasons".split())  # a name that ends in one of these is no object to paint


def thing_name(text):
    """A thing's name as the model wrote it, cleaned: lower case, no article, no number, no owner, without the reason
    written after it ("pear - summer fruit", "bicycle for youth"), at most four words. None when it is not a name,
    and None when its last word names no object (_NO_OBJECT): "youth", "rural living"."""
    text = re.sub(r"\(.*?\)", "", verse.plain(text).lower())
    text = re.split(r"\s+-+\s+|:|(?:^|\s+)for\s+", text.strip())[0].strip(" .,;:!?\"'*-<>[]{}")
    text = re.sub(r"^(?:(?:an?|the|some|one|two|three|a few|a single|my|our|her|his|their|\d+)\s+)+", "", text)
    text = re.sub(r"^[a-z]+'s\s+", "", text)  # "grandmother's teacup": the teacup
    words = text.split()
    if not words or len(words) > 4 or len(text) > 30 or not re.fullmatch(r"[a-z][a-z \-]*", text) or not _shape(text)[0]:
        return None
    if words[-1] in _NOT_A_THING or words[-1] in _NO_OBJECT or (words[0] in _NOT_A_THING and not (words[0] == "paper" and len(words) > 1 and words[1] not in STOCKS)):  # "paper boat" is a thing, "paper speckle" a stock
        return None
    return " ".join(words)


_PAINT_KEYS = ("paint", "paints", "painting", "paintings", "object", "objects", "thing", "things", "item", "items")
_CARD_KEYS = _PAINT_KEYS + ("page", "kind", "paper", "type", "ink", "marks", "poem")
_LINE_MARK = r"(?:[-•>+]+|\(?\d{1,2}[.)])"  # a bullet or a number before a line


def read_card(reply):
    """A card reply's lines, each read on its own: a line that cannot be read is left out and the rest of the card
    is kept. A bullet or a number before a line, a number after its key and brackets around a value are taken off."""
    out = dict(page=None, paint=[], paper=None, type=None, ink=None, marks=None, poem=None)
    text = re.sub(r"[*`#\"<>{}\[\]]+", "", verse.plain(reply))
    listing = False  # after "paint:" or "objects:" with nothing behind it: the marked lines under it are its things

    def things(value):
        for part in re.split(r"\s*(?:,|;|/|&|\||\band\b)\s*", value):
            name = thing_name(part)
            if name and name not in out["paint"]:
                out["paint"].append(name)

    for line in text.splitlines():
        found = re.match(rf"^\s*({_LINE_MARK}?)\s*([A-Za-z]+)\s*\d{{0,2}}\s*[:=]?\s*(.*?)\s*$", line)
        if not found:
            continue
        mark, key, value = found.group(1), found.group(2).lower(), re.sub(r"\(.*?\)", "", found.group(3)).strip(" .,").lower()
        if listing and mark and key not in _CARD_KEYS:
            things(re.sub(rf"^\s*{_LINE_MARK}\s*", "", re.sub(r"\(.*?\)", "", line)).lower())
            continue
        listing = key in _PAINT_KEYS and not value
        if key in ("page", "kind") and out["page"] is None:
            out["page"] = next((word for word in re.findall(r"[a-z]+", value) if word in KINDS), None)
        elif key in _PAINT_KEYS:
            things(value)
        elif key == "paper" and out["paper"] is None:
            out["paper"] = next((word for word in re.findall(r"[a-z]+", re.sub(r"cold[ -]press", "coldpress", value)) if word in STOCKS), None)
        elif key == "type" and out["type"] is None:
            out["type"] = next((word for word in re.findall(r"[a-z]+", value) if word in layout.MODES), None)
        elif key == "ink" and out["ink"] is None:
            out["ink"] = next((word for word in re.findall(r"[a-z]+", value) if word in INKS), None)
        elif key == "marks" and out["marks"] is None:
            out["marks"] = list(dict.fromkeys(mark for word in re.findall(r"[a-z]+", value) for mark in (word, word + "s", word[:-1]) if mark in layout.MARKS))  # "dates", "dot": the mark meant
        elif key == "poem" and out["poem"] is None:
            out["poem"] = next((zone for zone in ZONES if zone in value), None)
    return out


def _different(names):
    """Names that are different things, in order: "pear" and "pears" are one."""
    seen, out = [], []
    for name in names:
        shape = _shape(name)[0]
        if shape and shape not in seen:
            seen.append(shape)
            out.append(name)
    return out


SUBJECT = os.environ.get("WC_PAGE_SUBJECT", "1") != "0"  # 0: the card's things as the model named them, the subject not enforced
REF_ONLY = os.environ.get("WC_PAGE_REF_ONLY", "0") == "1"  # 1: only things that have a reference picture are painted (2026-12-13, the user: "items with refernce drawings so we can see how the model paints them")


def ask_refs(episode):
    """The things the ask names that have a reference picture, in the ask's order, as written: "a picnic: mango,
    blackberries and a yellow cup" -> ["mango", "blackberries", "yellow cup"]. The ask's subject is cut at commas,
    colons, "and", "with", "in", "on", "at", "after" and "from" ("green grapes after rain" -> "green grapes"); each
    piece is read as a thing's name (`thing_name`)."""
    out = []
    for part in re.split(r"\s*(?:[,;:]|\b(?:and|with|in|on|at|after|from)\b)\s*", episode["about"].lower()):
        name = thing_name(part)
        if name and look_up(name, kinds=("reference",))["source"] == "reference":
            out.append(name)
    return _different(out)


def _other_refs(names):
    """`_different`, and a name whose references are among an earlier name's is left out: "cake" after "birthday cake"."""
    seen, out = set(), []
    for name in _different(names):
        labels = set(look_up(name, kinds=("reference",)).get("labels") or [])
        if labels & seen:
            continue
        seen |= labels
        out.append(name)
    return out


def ask_subject(episode):
    """The thing the ask is about, when the harness knows it (2026-12-13, the user: "why doesnt the blueberry poem just
    draw blueberries"): the first word of the ask's subject that `look_up` finds, made singular. "blueberries in a tin
    cup" -> "blueberry", "a pair of cherries" -> "cherry", "summer pears, youth and rural living" -> "pear"; None when no
    word is known ("a quiet kitchen in winter"), and then the card stands as the model wrote it."""
    for word in re.findall(r"[a-z]+", episode["about"].lower()):
        if len(word) > 2 and word not in _NO_OBJECT and word not in _NOT_A_THING and look_up(singular(word))["source"] != "new":
            return singular(word)
    return None


def _names(subject, name):
    """Whether a thing the model named is the subject or a kind of it: "pair of cherries" is a cherry, "mug" is no blueberry."""
    return _shape(subject)[1] in _shape(name)[0]


def settle_card(episode, replies):
    """The page's card from the sampled replies: the first, in the order they were sampled, that names a kind of
    page and at least one thing. One exception: a card that names no known thing (`look_up` finds neither a
    reference nor a stored request for any of its things) gives way to the first later card that can be used and
    names a known thing; when no later card does, the first stands. The number of things is then made to fit the
    kind. With no reply that can be used, the kind and the things are taken from the first replies that name them; a
    kind no reply names is drawn, and things no reply names are taken from the ask's own words.
    The subject first (WC_PAGE_SUBJECT, on unless 0): when the harness knows what the ask is about (`ask_subject`), the
    first usable card that names it is taken over the rule above, the subject goes first among the card's things (so a
    page of one thing paints it), and when no card names it the subject is put first on the chosen card."""
    rng = np.random.default_rng(episode["seed"] + 11)
    readings = [read_card(reply or "") for reply in replies]
    forced = os.environ.get("WC_PAGE_KIND")
    chosen, source = None, None
    usable = [j for j, reading in enumerate(readings) if reading["page"] and reading["paint"]]
    subject = ask_subject(episode) if SUBJECT else None
    if usable:
        known_thing = lambda j: any(look_up(name)["source"] != "new" for name in readings[j]["paint"])  # noqa: E731
        source = usable[0] if known_thing(usable[0]) else next((j for j in usable[1:] if known_thing(j)), usable[0])
        if subject:
            source = next((j for j in usable if any(_names(subject, name) for name in readings[j]["paint"])), source)
        chosen = dict(readings[source])
    if chosen is None:  # a kind without things, or things without a kind: take what there is
        things = next((reading["paint"] for reading in readings if reading["paint"]), [])
        kind = next((reading["page"] for reading in readings if reading["page"]), None)
        if not things:  # the ask's own words: its first three that are known, else the last word of its first phrase, else a pear
            words = [word for word in re.findall(r"[a-z]+", episode["about"].lower()) if len(word) > 2]
            last = re.findall(r"[a-z]+", re.split(r"[,;]| and ", episode["about"].lower())[0])[-1:]
            things = [singular(word) for word in words if look_up(word)["source"] != "new"][:3] or [name for name in (thing_name(singular(word)) for word in last) if name] or ["pear"]
        chosen, source = dict(page=kind, paint=things, paper=None, type=None, ink=None, marks=None, poem=None), None
    things = _different(chosen["paint"]) or ["pear"]
    if subject:  # the subject first: the one thing of a page of one thing, kept when a page of several is cut to its count
        hit = next((name for name in things if _names(subject, name)), None)
        things = [hit] + [name for name in things if name != hit] if hit else _different([subject] + things)
    forced = episode.get("kind") or forced
    if REF_ONLY:  # the things the ask names that have a reference; the card's that have one only fill a page of several up to its least count
        named = ask_refs(episode)
        more = [name for name in things if look_up(name, kinds=("reference",))["source"] == "reference"]
        planned = forced if forced in KINDS else chosen["page"]
        least = KINDS[planned]["count"][0] if planned in KINDS and KINDS[planned]["cast"] == "several" else 1
        things = _other_refs(named + more[: max(0, least - len(named))] if named else more) or ["pear"]
    kind = forced if forced in KINDS else chosen["page"]
    if kind is None:
        kind = (ONE if len(things) == 1 else SEVERAL)[int(rng.integers(0, 3))]
    if kind in ONE:
        things = things[:1]
    elif len(things) < 2:  # a page of several things with one thing named: a page of one thing instead
        kind = ONE[int(rng.integers(0, len(ONE)))]
    else:
        things = things[: KINDS[kind]["count"][1]]
    card = {key: chosen.get(key) for key in ("paper", "type", "ink", "marks", "poem")}
    episode["card"] = dict(kind=kind, things=things, source=source, subject=subject, **card)
    episode["card_replies"] = [dict(reply=reply, read=reading) for reply, reading in zip(replies, readings)]
    return episode["card"]


# ---- views: the fuller request of each thing ----

VIEW_EXAMPLES = ("pear", "teacup", "frog", "sock", "potted plant", "alarm clock")


def view_system():
    views = known()["views"]
    shown = "".join(f"{thing}: {views[thing][0]}\n" for thing in VIEW_EXAMPLES if thing in views)
    return (
        "You write the words a watercolor painter is given for one object: one line of 10 to 25 words that starts with \"a\" or \"an\" and gives the object's colour, "
        "the object, the side it is seen from, then one to three of its parts. The object is alone on the sheet: no background, no people, no lettering.\n"
        "Examples:\n" + shown + "Reply with the line for the object you are given and nothing else."
    )


def view_messages(name, filler=0):
    return [{"role": "system", "content": common.FILLER * filler + view_system()}, {"role": "user", "content": [{"type": "text", "text": name}]}]


def read_view(reply, name):
    """The fuller request the model wrote for `name`, or None when it is not one: of the reply's first three lines
    the first that is a line of 6 to 34 words, starts as the stored ones do and names the thing. A bullet or a
    number before the line is taken off, and of several sentences the first is kept."""
    lines = [line.strip() for line in re.sub(r"[*`#\"]+", "", verse.plain(reply)).splitlines() if line.strip()]
    head = _shape(name)[1]
    for line in lines[:3]:  # the line may stand under a line of talk
        text = re.sub(r"^(?:[-•>]+\s*|\(?\d{1,2}[.)]\s+)?(?:paint\s+)?(?:[a-z \-]{1,30}:\s*)?", "", line, flags=re.I).strip()
        text = " ".join(re.split(r"\.\s+(?=[A-Z])", text)[0].rstrip(".").split())  # its first sentence
        words = text.split()
        if not 6 <= len(words) <= 34 or len(text) > 220 or not re.match(r"^(?:an?|two|three|the)\s", text, re.I) or not re.fullmatch(r"[A-Za-z0-9 ,;'\-]+", text):
            continue
        said = {part for word in re.findall(r"[a-z]+", text.lower()) for form in (word, singular(word)) for part in (form, *_SPLIT.get(form, form).split())}  # the line's words as _shape holds them: "kitten" is also "cat"
        if head and head not in said and not any(head in word and len(word) > len(head) + 2 for word in said):
            continue
        return text[0].lower() + text[1:]
    return None


def _a(name):
    """`name` as it is asked for: with its article, or without one when it is a plural ("plums", "autumn leaves";
    "pair of cherries" gets one). A singular that ends in s is read as a plural ("lens")."""
    head = re.split(r"\s+(?:of|with|in|on|and)\s+", name)[0].split()[-1]
    return name if head in common.PLURAL or singular(head) != head else common.a(name)


def settle_things(episode):
    """Look every thing of the card up and lay out its tries: which request each try is painted from. A thing
    with nothing known waits for `settle_views`."""
    one = episode["card"]["kind"] in ONE
    tries = K_ONE if one else K
    things = []
    for t, name in enumerate(episode["card"]["things"]):
        rng = np.random.default_rng(episode["seed"] + 101 + t)
        found = look_up(name)
        thing = dict(name=name, source=found["source"], says=name, tries=[], asks=[])
        if found["source"] == "reference":
            refs = [found["refs"][i] for i in rng.permutation(len(found["refs"]))][: None if REF_EACH else (4 if one else 1)]  # a page of one thing shows up to four of its references; WC_PAGE_REF_EACH=1: every try its own, drawn at random from all of them
            label = found["label"] or name
            thing.update(label=label, refs=[ref["name"] for ref in refs], says=label if found["label"] and len(_shape(found["label"])[0]) >= len(_shape(name)[0]) else name)
            thing["judge_ask"] = f"Paint a watercolor painting of {refs[0]['caption']}." if len(refs) == 1 else common.ask_label(label) if found["label"] else f"Paint {_a(name)}."
            stored = look_up(name, kinds=("view",)) if REF_FORM != "copy" else dict(source="new")
            if stored["source"] == "view":  # only stored words that say all of the label: the stored "cup" is a pale blue cup, which a "yellow cup" is not (2026-12-13); else the reference's caption
                texts = [text for text in stored["texts"] if _words(found["label"] or name) <= _words(text)]
                stored = dict(stored, texts=texts) if texts else dict(source="new")
            for k in range(tries):
                ref = refs[k % len(refs)]
                if REF_FORM == "copy":
                    thing["asks"].append(dict(form="copy", ref=ref["name"], caption=ref["caption"]))
                elif stored["source"] == "view":  # no picture: the words stage 3 trained on, when the thing has them
                    thing["asks"].append(dict(form="view", ask=f"Paint {stored['texts'][k % len(stored['texts'])]}."))
                else:
                    thing["asks"].append(dict(form="view", ask=f"Paint {ref['caption']}.", ref=ref["name"]))
            if REF_FORM != "copy" and stored["source"] == "view":
                thing["judge_ask"] = f"Paint {stored['texts'][0]}." if len(stored["texts"]) == 1 else f"Paint {common.a(stored['key'])}."
        elif found["source"] == "view":
            texts = [found["texts"][i] for i in rng.permutation(len(found["texts"]))][: (len(found["texts"]) if one else 1)]
            thing.update(key=found["key"], views=texts, judge_ask=f"Paint {texts[0]}." if len(texts) == 1 else f"Paint {common.a(found['key'])}.")
            thing["asks"] = [dict(form="view", ask=f"Paint {texts[k % len(texts)]}.") for k in range(tries)]
        things.append(thing)
    episode["things"] = things
    return things


def settle_views(episode, replies):
    """`replies`: thing index -> the sampled replies. The first that reads as a fuller request is the thing's;
    without one the thing is asked for by its name alone."""
    tries = K_ONE if episode["card"]["kind"] in ONE else K
    for t, thing in enumerate(episode["things"]):
        if thing["source"] != "new":
            continue
        written = [read_view(reply or "", thing["name"]) for reply in replies.get(t, [])]
        view = next((text for text in written if text), None)
        thing["view_replies"] = list(replies.get(t, []))
        ask = f"Paint {view}." if view else f"Paint {_a(thing['name'])}."
        thing.update(views=[view] if view else [], judge_ask=ask, asks=[dict(form="view", ask=ask) for _ in range(tries)])
        if not view:
            thing["source"] = "name"
    return episode["things"]


# ---- the poem ----

POEM_EXAMPLES = {  # one of each form, on another subject. A candidate that repeats a line of it is refused (`add_poems`).
    "haiku": ("a night train", "the last train pulls out\na paper cup on the bench\nstill warm in my hand"),
    "tanka": ("low tide", "low tide at evening\nthe boats lean on their shadows\ngulls walk the wet sand\nI wait where my father stood\nand count the waves he counted"),
    "double haiku": ("a night train", "the last train pulls out\na paper cup on the bench\nstill warm in my hand\n\nmorning, the same bench\nsomeone else's coat and bag\nthe timetable hums"),
}


def poem_system(form):
    subject, example = POEM_EXAMPLES[form]
    return (
        "You are a poet. You write one short poem in English for a page of a small illustrated book.\n"
        f"The poem is a {form}: {verse.FORMS[form]['says']}. Every line must have exactly its number of syllables.\n"
        "Use plain words for things that can be seen, heard or touched. Leave something unsaid. No rhyme, no title, no explanation. "
        "Do not use the words haiku, tanka, poem or syllable. A line has at most 40 characters and only letters and , . ; : ! ? ' -\n"
        f"Reply with the poem and nothing else, each line of the poem on its own line{', an empty line between the two haiku' if form == 'double haiku' else ''}.\n"
        f"Example of the form, on another subject ({subject}):\n{example}\n"
    )


def _poem_ask(episode):
    things = [thing["says"] for thing in episode["things"]]
    beside = f"Painted on the page beside the poem: {', '.join(things)}.\n" if things else ""
    return f"Subject: {episode['about']}.\n{beside}"


def poem_messages(episode, filler=0):
    text = _poem_ask(episode) + f"Write the {episode['form']}."
    return [{"role": "system", "content": common.FILLER * filler + poem_system(episode["form"])}, {"role": "user", "content": [{"type": "text", "text": text}]}]


def mend_messages(episode, draft, filler=0):
    """The request that shows a draft back: its lines with their syllables as counted, and what is off. The lines
    go through common._plain, as all text of the model's that is put into a request."""
    note = verse.repair_note([common._plain(line) for line in draft["lines"]], draft, episode["form"])
    text = _poem_ask(episode) + f"Your draft, with its syllables as counted:\n{note}\nWrite the whole {episode['form']} again so that nothing is off and every line has its number of syllables. Keep what is good in it."
    return [{"role": "system", "content": common.FILLER * filler + poem_system(episode["form"])}, {"role": "user", "content": [{"type": "text", "text": text}]}]


def _borrowed(lines, form):
    """Does a candidate repeat a line of the request's example?"""
    mine = {re.sub(r"[^a-z ]", "", line.lower()).strip() for line in lines}
    return any(re.sub(r"[^a-z ]", "", line.lower()).strip() in mine for line in POEM_EXAMPLES[form][1].splitlines() if line.strip())


def add_poems(episode, replies, round_=0, parents=None):
    """Read sampled poems into the episode's candidates. `parents`: for a mending round, the id of the candidate
    each reply rewrites. That candidate is marked "shown", also when the rewrite repeats a poem read before and
    is left out."""
    candidates = episode.setdefault("poems", [])
    for j, reply in enumerate(replies):
        if parents is not None:
            candidates[parents[j]]["shown"] = True  # shown back, whatever came of it
        lines = verse.read(reply.get("reply") or "", episode["form"]) if reply.get("ended", True) else []
        found = verse.check(lines, episode["form"], episode["about"]) if lines else dict(ok=False, off=99, counts=[], faults=["nothing that reads as a poem" if reply.get("ended", True) else "ran out of room"], named=None)
        if lines and _borrowed(lines, episode["form"]):
            found = {**found, "ok": False, "faults": found["faults"] + ["repeats the request's example"]}
        if lines and any(candidate["lines"] == lines for candidate in candidates):
            continue  # written before
        candidates.append(dict(id=len(candidates), round=round_, parent=None if parents is None else parents[j], reply=reply.get("reply"), lines=lines, **found))
    return candidates


def exact(episode):
    """The candidates that hold the form with every line on its number."""
    return [candidate for candidate in episode.get("poems", []) if candidate["ok"] and candidate["off"] == 0]


def to_mend(episode):
    """The drafts shown back in a mending round: none when ENOUGH candidates hold the form exactly; else, of the
    candidates with the form's number of lines that are off their count or have another fault, the MEND_FROM
    nearest to the form. A draft is shown back once."""
    if len(exact(episode)) >= ENOUGH:
        return []
    want = len(verse.FORMS[episode["form"]]["lines"])
    drafts = [c for c in episode.get("poems", []) if (c["off"] > 0 or not c["ok"]) and len(c["lines"]) == want and not c.get("shown") and "repeats the request's example" not in c["faults"]]
    return sorted(drafts, key=lambda c: (c["off"], c["id"]))[:MEND_FROM]


_COUNT_FAULT = re.compile(r"\bsyllables? and needs \d|\blines? and a\b")  # verse.check's faults about a count


def choose_poem(episode, scores=None):
    """The poem that is printed, with "held": whether it holds its form. The candidates that hold the form exactly
    are chosen from first, then those that hold it within the slack (in both, a candidate whose first line ends
    in a colon after the others: it may be a heading over a poem one line short), then, with "held" False and a
    note in the page's record, those that only have the form's number of lines. Among them: the one the judge
    scored highest when there are `scores` (candidate id -> number), then the one with the fewest faults that are
    not about a count (a line that cannot be printed, a line about the poem), the one nearest its form, one that
    names the subject before one that does not, an earlier one before a later. None when nothing with the form's
    number of lines was written, so a refusal or a fragment is never printed as the poem."""
    candidates = [c for c in episode.get("poems", []) if c["lines"] and "repeats the request's example" not in c["faults"]]
    want = len(verse.FORMS[episode["form"]]["lines"])
    other = lambda c: sum(not _COUNT_FAULT.search(fault) for fault in c["faults"])  # noqa: E731
    plain = [c for c in candidates if not c["lines"][0].endswith(":")]  # a first line that ends in a colon may be a heading over a poem one line short: such a candidate is taken after the others that hold the form
    for pool, held in (([c for c in plain if c["ok"] and c["off"] == 0], True), ([c for c in plain if c["ok"]], True), ([c for c in candidates if c["ok"] and c["off"] == 0], True), ([c for c in candidates if c["ok"]], True), ([c for c in candidates if len(c["lines"]) == want], False)):
        if pool:
            best = min(pool, key=lambda c: (-(scores or {}).get(c["id"], 0.0) if scores else 0.0, other(c), c["off"], not c["named"], c["id"]))
            return dict(best, held=held)
    return None


# ---- paintings: which tries go on the page ----


def sanity(try_):
    """A number for ordering tries the judge did not tell apart: painted as written (0.2), 4% to 60% of the sheet
    covered (0.5), four steps or more (0.2); -1 for a try that painted nothing."""
    if not try_.get("ops"):
        return -1.0
    covered = try_.get("coverage") or 0.0
    return (0.2 if try_.get("verdict") == "ok" else 0.0) + (0.5 if 0.04 <= covered <= 0.6 else 0.0) + (0.2 if len(try_["ops"]) >= 4 else 0.0)


def pick(thing, ratings, one, single=False):
    """The tries of a thing that go on the page, best first. `ratings`: try number -> the judge's score on the
    user's scale (-4 .. 4), or {} without a judge. A page of several things takes the best try of each. A page of
    one thing takes the best TOP and, if the judge did not dislike it (MID_FLOOR), the best of the rest (the user,
    2026-12-10: "the top 4 scoring samples + 1 of the mid scoring ones"); `single` (a plate) takes the best alone.
    A try the judge called incomprehensible (-4) is never shown while another is left.
    Returns (tries, weak): weak when the best try is one the judge disliked (-1 or lower)."""
    painted = [try_ for try_ in thing["tries"] if try_.get("ops")]
    rated = lambda try_: ratings.get(try_["k"]) if ratings.get(try_["k"]) is not None else 0.0  # noqa: E731
    order = sorted(painted, key=lambda try_: (-rated(try_), -sanity(try_), try_["k"]))
    clear = [try_ for try_ in order if rated(try_) > -4] or order
    if not clear:
        return [], True
    weak = bool(ratings) and rated(clear[0]) <= -1
    if not one or single:
        return clear[:1], weak
    shown = clear[:TOP]
    rest = [try_ for try_ in clear[TOP:] if rated(try_) >= MID_FLOOR]
    return shown + rest[:1], weak


def page_things(episode, ratings):
    """What a page is made from once the tries are scored: (kind, the chosen tries in page order, the names of the
    things they show, notes). `ratings`: thing index -> {try number -> score}. A thing whose every try failed is
    left off; when that leaves one thing on a page of several, the page becomes a page of one thing."""
    kind, notes = {"garland": "stack"}.get(episode["card"]["kind"], episode["card"]["kind"]), []  # a card sampled before the stack took the garland's place
    one = kind in ONE
    chosen = []
    for t, thing in enumerate(episode["things"]):
        tries, weak = pick(thing, ratings.get(t, {}), one, single=kind == "plate")
        if not tries:
            notes.append(f"{thing['name']}: no try was painted, left off the page")
            continue
        if weak:
            notes.append(f"{thing['name']}: the judge disliked its best try")
        chosen.append((t, thing, tries))
    if not chosen:
        return kind, [], [], notes + ["nothing was painted"]
    if not one and len(chosen) == 1:
        kind = "plate"
        notes.append("one thing left: a plate page instead")
    picked = [dict(thing=t, name=thing["says"], k=try_["k"], ops=try_["ops"], rating=ratings.get(t, {}).get(try_["k"])) for t, thing, tries in chosen for try_ in tries]
    return kind, picked, [thing["says"] for _, thing, _ in chosen], notes


def card_for_layout(episode):
    """The model's card as leaf.layout.plan reads it."""
    card = episode["card"]
    out = {key: card[key] for key in ("paper", "type", "ink", "marks") if card.get(key) is not None}
    if card.get("poem") in ZONES:
        out["zone"] = list(ZONES[card["poem"]])
    return out


def start(asks, seed, date):
    """One episode for every ask. An ask may start with a kind of page in brackets, "[album] a tanka about figs": that
    page is of that kind, as WC_PAGE_KIND is for every page, and the brackets are not part of the ask."""
    out = []
    for n, ask in enumerate(asks):
        tag = re.match(r"\s*\[([a-z]+)\]\s*", ask)
        kind = tag.group(1) if tag and tag.group(1) in KINDS else None
        ask = ask[tag.end():] if kind else ask
        form, about = verse.form_of(ask)
        out.append(dict(n=n, ask=ask.strip(), form=form, about=about, seed=seed_of(seed, n, ask.strip()) % (2**31), date=date, **({"kind": kind} if kind else {})))
    return out
