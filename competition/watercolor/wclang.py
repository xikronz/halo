"""The six painting steps of wetpaper.py written one per line in whole numbers (the "lines" form).

Same steps, same renderer, fewer tokens than the JSON form: load, water and wetting amount are percentages.
  wet cx cy rx ry amount
  ellipse pigment load water cx cy rx ry
  wash pigment load water x y x y ...
  stroke pigment width load water x y x y ...
  pencil pigment width load x y x y ...
  dry ticks
The reader forgives the two slips the untrained model makes most: a stroke without its water number (it gets 20) and
a pencil line with one (it is dropped); a stroke or pencil line with a single point is a dab. What it hands back is
always written in the full form above.
"""

import re

from wetpaper import MAX_EDITS, ProgramError, validate_program

DEFAULT_WATER = 20  # percent, for a stroke written without its water
NUMBERED = re.compile(r"^\s*\d+\s*[:.)]\s+")
FENCE = re.compile(r"^```[a-zA-Z]*\s*\n(.*?)\n?```\s*$", re.S)


def _ints(words, count=None):
    if any(not re.fullmatch(r"\d{1,3}", w) for w in words):
        raise ProgramError("A step takes whole numbers of at most three digits.")
    if count is not None and len(words) != count:
        raise ProgramError(f"Expected {count} numbers.")
    return [int(w) for w in words]


def _pairs(values, minimum):
    if len(values) % 2 or len(values) < 2 * minimum:
        raise ProgramError(f"Expected at least {minimum} points, each an x and a y.")
    return [[values[i], values[i + 1]] for i in range(0, len(values), 2)]


def parse_step(line):
    """One line -> one wetpaper operation (not yet range-checked)."""
    words = line.split()
    if not words:
        raise ProgramError("Empty step.")
    name, rest = words[0], words[1:]
    if name == "dry":
        return ["dry", _ints(rest, 1)[0]]
    if name == "wet":
        cx, cy, rx, ry, amount = _ints(rest, 5)
        return ["wet", [cx, cy, rx, ry], amount / 100]
    if name not in ("ellipse", "wash", "stroke", "pencil") or not rest:
        raise ProgramError(f"Unknown step: {name!r}.")
    color, numbers = rest[0], _ints(rest[1:])
    if name == "ellipse":
        if len(numbers) != 6:
            raise ProgramError("ellipse takes load, water and four numbers.")
        return ["ellipse", numbers[2:], color, numbers[0] / 100, numbers[1] / 100]
    if name == "wash":
        return ["wash", _pairs(numbers[2:], 3), color, numbers[0] / 100, numbers[1] / 100] if len(numbers) > 2 else _short()
    if name == "stroke":
        # width load water points; a line written without its water (an even count of numbers) gets a little
        if len(numbers) >= 4 and len(numbers) % 2 == 0:
            numbers = numbers[:2] + [DEFAULT_WATER] + numbers[2:]
        return ["stroke", _path(numbers[3:]), numbers[0], color, numbers[1] / 100, numbers[2] / 100] if len(numbers) > 3 else _short()
    # width load points; a line written with a water number as a stroke has one (an odd count) loses it
    if len(numbers) >= 5 and len(numbers) % 2 == 1:
        numbers = numbers[:2] + numbers[3:]
    return ["pencil", _path(numbers[2:]), numbers[0], color, numbers[1] / 100] if len(numbers) > 2 else _short()


def _path(values):
    """The points of a line; a single point is a dab (the point twice)."""
    points = _pairs(values, 1)
    return points * 2 if len(points) == 1 else points


def _short():
    raise ProgramError("A step is missing its numbers.")


def _percent(value):
    return str(round(value * 100))


def _flat(points):
    return " ".join(str(round(c)) for point in points for c in point)


def write_step(op):
    match op:
        case ["dry", ticks]:
            return f"dry {ticks}"
        case ["wet", shape, amount]:
            return f"wet {_flat([shape])} {_percent(amount)}"
        case ["ellipse", shape, color, load, water]:
            return f"ellipse {color} {_percent(load)} {_percent(water)} {_flat([shape])}"
        case ["wash", shape, color, load, water]:
            return f"wash {color} {_percent(load)} {_percent(water)} {_flat(shape)}"
        case ["stroke", path, width, color, load, water]:
            return f"stroke {color} {round(width)} {_percent(load)} {_percent(water)} {_flat(path)}"
        case ["pencil", path, width, color, load]:
            return f"pencil {color} {round(width)} {_percent(load)} {_flat(path)}"
    raise ProgramError("Not a painting step.")


def write(ops, numbered=False):
    return "\n".join((f"{i + 1}: " if numbered else "") + write_step(op) for i, op in enumerate(ops))


def body(text):
    """The reply without one surrounding code fence."""
    text = text.strip()
    fenced = FENCE.match(text)
    return fenced.group(1) if fenced else text


def parse(text):
    """A whole program -> validated wetpaper operations. Lines may carry the numbering the model was shown."""
    lines = [NUMBERED.sub("", line) for line in body(text).splitlines() if line.strip()]
    return validate_program([parse_step(line) for line in lines])


def revise(original, text):
    """`keep`, or 1 to MAX_EDITS lines `append <step>`, `replace <n> <step>`, `delete <n>`. Numbers are the first
    try's own (from 1) whatever the order of the edits; appended steps go last, in the order written."""
    reply = body(text)
    if reply.strip().lower().strip(".`") == "keep":
        return validate_program(list(original))
    lines = [line for line in reply.splitlines() if line.strip()]
    if not 1 <= len(lines) <= MAX_EDITS:
        raise ProgramError(f"Expected keep or 1 to {MAX_EDITS} edit lines.")
    result, added, touched = list(original), [], set()
    for line in lines:
        words = line.split(None, 2)
        if words[0] == "append" and len(words) > 1:
            added.append(parse_step(line.split(None, 1)[1]))
            continue
        if words[0] not in ("replace", "delete") or len(words) < 2 or not re.fullmatch(r"\d{1,2}", words[1].rstrip(":")):
            raise ProgramError("An edit line is append <step>, replace <n> <step> or delete <n>.")
        index = int(words[1].rstrip(":")) - 1
        if not 0 <= index < len(original) or index in touched:
            raise ProgramError("An edit names a step that is not in the first try, or names it twice.")
        touched.add(index)
        if words[0] == "delete":
            if len(words) != 2:
                raise ProgramError("delete takes a step number only.")
            result[index] = None
        else:
            if len(words) != 3:
                raise ProgramError("replace takes a step number and the new step.")
            result[index] = parse_step(words[2])
    return validate_program([op for op in result if op is not None] + added)
