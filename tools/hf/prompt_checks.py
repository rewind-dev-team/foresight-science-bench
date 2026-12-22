"""Check task text against the catalog and the unscored illustration."""
import math


def check_title(task, lines, title):
    def plain(line):
        return line.strip().strip("#* ").strip()

    body = (line.strip() for line in lines[1:] if line.strip())
    if plain(next(body, "")) != title:
        raise ValueError(f"{task}: task title differs from the catalog")
    subtitle = next(body, "")
    if plain(subtitle) == title or subtitle.startswith("# "):
        raise ValueError(f"{task}: repeated task title")


def check_separation(task, outputs, tolerances, shapes):
    """At least one required entry must distinguish the two evaluation studies."""
    a, b = outputs
    if not shapes or any(set(x) != set(shapes) for x in (a, b, tolerances)):
        raise ValueError(f"{task}: inconsistent target fields")
    separated = False
    for key, shape in shapes.items():
        atol, rtol = tolerances[key]
        if not all(math.isfinite(x) and x >= 0 for x in (atol, rtol)):
            raise ValueError(f"{task}/{key}: invalid tolerance")
        left, right = a[key], b[key]
        if len(left) != math.prod(shape) or len(right) != math.prod(shape):
            raise ValueError(f"{task}/{key}: wrong target size")
        for x, y in zip(left, right):
            if not math.isfinite(x) or not math.isfinite(y):
                raise ValueError(f"{task}/{key}: non-finite target")
            # Equality still permits the endpoint shared by both closed intervals.
            if abs(x - y) > (atol + rtol * abs(x)) + (atol + rtol * abs(y)):
                separated = True
    if not separated:
        raise ValueError(f"{task}: one constant output can satisfy both studies")


def check_examples(task, examples, prefixes):
    if not isinstance(examples, dict) or not prefixes or examples.keys() != prefixes.keys():
        raise ValueError(f"{task}: illustration keys differ")
    for key, values in prefixes.items():
        shown = examples[key]
        if not values or not isinstance(shown, list) or len(shown) != len(values):
            raise ValueError(f"{task}/{key}: missing or incomplete illustration")
        for actual, expected in zip(shown, values):
            # Floats in the prompt are rounded to six decimal places.
            if (type(actual) not in (int, float) or not math.isfinite(actual)
                    or not math.isclose(actual, expected, rel_tol=0, abs_tol=5.00001e-7)):
                raise ValueError(f"{task}/{key}: illustration differs from the array")
