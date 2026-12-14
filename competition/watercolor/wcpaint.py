"""The pure watercolor language (the "paint" way): five steps, one a line, whole numbers. No pencil, no second turn.

  wet cx cy rx ry amount
  ellipse pigment load water cx cy rx ry
  wash pigment load water x y x y ...
  stroke pigment width load water x y x y ...
  dry ticks
Load, water and amount are percentages; coordinates run 0 to 511.

The reader takes a painting as the model meant it where that can be told, and says what it did (round 1 lost two
drafts in three to one unreadable line each):
  - a number off its scale is brought to the nearest allowed value (512 for the sheet's edge, a brush 60 wide);
  - a stroke with an even count of numbers: when its third number can be a percentage its points have one number
    too many and the last is left out; otherwise its water is missing and it gets DEFAULT_WATER. One written with
    its width alone (an odd count whose second or third number cannot be a percentage) gets DEFAULT_LOAD as well;
  - a wash written without load and water (its first or second number cannot be a percentage) gets both defaults;
    one whose points have one number too many loses the last;
  - a line that still cannot be read is left out, at most SLACK lines a painting; more refuse the painting.
`read` returns the operations and the repairs made; `write` gives the one full form, which is what is trained on.
"""

import re

import wclang
from wetpaper import MAX_EDITS, MAX_OPS, PIGMENTS, SIZE, ProgramError, validate_program

DEFAULT_LOAD, DEFAULT_WATER = 60, 20  # percent
SLACK = 2  # unreadable lines a painting may have
NUMBER = re.compile(r"-?\d{1,4}(\.\d+)?")
TOP = SIZE - 1


def _numbers(words):
    if not words or any(not NUMBER.fullmatch(w) for w in words):
        raise ProgramError("A step takes its command, then whole numbers.")
    return [round(float(w)) for w in words]


def _clamp(value, low, high, notes):
    if not low <= value <= high:
        notes.append(f"{value} brought into {low}..{high}")
    return min(max(value, low), high)


def _points(values, minimum, notes):
    if len(values) % 2 or not 2 * minimum <= len(values) <= 96:
        raise ProgramError(f"Expected {minimum} to 48 points, each an x and a y.")
    values = [_clamp(v, 0, TOP, notes) for v in values]
    return [[values[i], values[i + 1]] for i in range(0, len(values), 2)]


def _oval(values, notes):
    return [_clamp(values[0], 0, TOP, notes), _clamp(values[1], 0, TOP, notes), _clamp(values[2], 1, 256, notes), _clamp(values[3], 1, 256, notes)]


def read_step(line, notes):
    """One line -> one wetpaper operation. `notes` collects what was repaired."""
    words = wclang.NUMBERED.sub("", line).split()
    name, rest = words[0], words[1:]
    if name == "dry":
        ticks = _numbers(rest)
        if len(ticks) != 1:
            raise ProgramError("dry takes one number.")
        return ["dry", _clamp(ticks[0], 1, 8, notes)]
    if name == "wet":
        values = _numbers(rest)
        if len(values) != 5:
            raise ProgramError("wet takes five numbers.")
        return ["wet", _oval(values, notes), _clamp(values[4], 1, 100, notes) / 100]
    if name not in ("ellipse", "wash", "stroke"):
        raise ProgramError(f"Unknown step: {name[:24]!r}.")
    if not rest or rest[0] not in PIGMENTS:
        raise ProgramError("Choose a pigment from the palette.")
    color, n = rest[0], _numbers(rest[1:])
    if name == "ellipse":
        if len(n) != 6:
            raise ProgramError("ellipse takes load, water and four numbers.")
        return ["ellipse", _oval(n[2:], notes), color, _clamp(n[0], 1, 100, notes) / 100, _clamp(n[1], 0, 100, notes) / 100]
    if name == "wash":
        if len(n) >= 9 and len(n) % 2 == 1 and n[0] <= 100 and n[1] <= 100:
            n = n[:-1]  # load and water are there and the points have one number too many: the last is left out
            notes.append("wash's unpaired last number left out")
        elif len(n) >= 6 and len(n) % 2 == 0 and (n[0] > 100 or n[1] > 100):
            n = [DEFAULT_LOAD, DEFAULT_WATER] + n
            notes.append("wash given load and water")
        return ["wash", _points(n[2:], 3, notes), color, _clamp(n[0], 1, 100, notes) / 100, _clamp(n[1], 0, 100, notes) / 100]
    if len(n) < 3:
        raise ProgramError("A stroke is missing its numbers.")
    if len(n) % 2 == 0 and n[2] <= 100:
        # Width, load and water are all there and the points have one number too many. Until 2026-12-07 this line
        # was given a water, which made the model's own water an x and every later pair a (y, x): a stroke slashed
        # across the sheet in 43% of such lines, and those were then trained on.
        n = n[:-1]
        notes.append("stroke's unpaired last number left out")
    elif len(n) % 2 == 0:
        n = n[:2] + [DEFAULT_WATER] + n[2:]
        notes.append("stroke given water")
    elif n[1] > 100 or n[2] > 100:
        n = n[:1] + [DEFAULT_LOAD, DEFAULT_WATER] + n[1:]
        notes.append("stroke given load and water")
    points = _points(n[3:], 1, notes)
    return ["stroke", points * 2 if len(points) == 1 else points, _clamp(n[0], 1, 48, notes), color, _clamp(n[1], 1, 100, notes) / 100, _clamp(n[2], 0, 100, notes) / 100]


def read(text):
    """A whole program -> (validated operations, repairs made). Raises ProgramError when it cannot be painted."""
    lines = [line for line in wclang.body(text).splitlines() if line.strip()]
    if len(lines) > MAX_OPS + SLACK:
        raise ProgramError(f"Expected 1 to {MAX_OPS} steps.")
    ops, notes, left_out = [], [], []
    for line in lines:
        try:
            ops.append(read_step(line, notes))
        except ProgramError as error:
            left_out.append(str(error))
    if len(left_out) > SLACK:
        raise ProgramError(left_out[0])
    if not ops:
        raise ProgramError(left_out[0] if left_out else "Empty program.")
    return validate_program(ops), notes + [f"left out: {why}" for why in left_out]


def write(ops):
    return wclang.write(ops)


def revise(original, text):
    """A refine reply applied to the first try -> (operations, repairs made, kept). The reply is `keep`, or 1 to
    MAX_EDITS lines `append <step>`, `replace <n> <step>`, `delete <n>`; numbers are the first try's own (from 1)
    whatever the order of the edits, appended steps go last. Lines after the first MAX_EDITS are not read. An edit
    line that cannot be read is left out (at most SLACK of them); a reply with no readable edit is refused."""
    reply = wclang.body(text)
    if reply.strip().lower().strip(".`") == "keep":
        return validate_program(list(original)), [], True
    lines = [line for line in reply.splitlines() if line.strip()][:MAX_EDITS]  # edits past the limit are not read
    if not lines:
        raise ProgramError(f"Expected keep or 1 to {MAX_EDITS} edit lines.")
    result, added, touched, notes, left_out = list(original), [], set(), [], []
    for line in lines:
        words = line.split(None, 2)
        try:
            if words[0] == "append" and len(words) > 1:
                added.append(read_step(line.split(None, 1)[1], notes))
                continue
            if words[0] not in ("replace", "delete") or len(words) < 2 or not re.fullmatch(r"\d{1,2}", words[1].rstrip(":")):
                raise ProgramError("An edit line is append <step>, replace <n> <step> or delete <n>.")
            index = int(words[1].rstrip(":")) - 1
            if not 0 <= index < len(original) or index in touched:
                raise ProgramError("An edit names a step that is not in the first try, or names it twice.")
            if words[0] == "delete":
                result[index] = None
            elif len(words) == 3:
                result[index] = read_step(words[2], notes)
            else:
                raise ProgramError("replace takes a step number and the new step.")
            touched.add(index)
        except ProgramError as error:
            left_out.append(str(error))
    if len(left_out) > SLACK or len(left_out) == len(lines):
        raise ProgramError(left_out[0])
    ops = [op for op in result if op is not None] + added
    if len(ops) > MAX_OPS:
        raise ProgramError(f"Expected 1 to {MAX_OPS} steps.")
    return validate_program(ops), notes + [f"left out: {why}" for why in left_out], False


def write_edits(original, text):
    """The readable edit lines of a refine reply in their full form (what a refine row trains on)."""
    out = []
    for line in [line for line in wclang.body(text).splitlines() if line.strip()][:MAX_EDITS]:
        words = line.split(None, 2)
        try:
            if words and words[0] == "append" and len(words) > 1:
                out.append("append " + wclang.write_step(read_step(line.split(None, 1)[1], [])))
            elif words and words[0] == "delete" and len(words) >= 2 and 0 < int(words[1].rstrip(":")) <= len(original):
                out.append(f"delete {int(words[1].rstrip(':'))}")
            elif words and words[0] == "replace" and len(words) == 3 and 0 < int(words[1].rstrip(":")) <= len(original):
                out.append(f"replace {int(words[1].rstrip(':'))} " + wclang.write_step(read_step(words[2], [])))
        except (ProgramError, ValueError):
            continue
    return "\n".join(out)
