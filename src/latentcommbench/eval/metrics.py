from collections import Counter, defaultdict
from fractions import Fraction
import re
import string


def final_text(text):
    return text.rsplit("</think>", 1)[-1].strip()


def unformat(text):
    """Strip Markdown emphasis and backticks around final answers."""
    return re.sub(r"\*\*|__|`", "", text)


def boxed_answers(text):
    """Yield balanced boxed contents, including nested fractions/text wrappers."""
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, start = 1, match.end()
        for end in range(start, len(text)):
            if text[end] in '{}' and (end == 0 or text[end - 1] != '\\'):
                depth += 1 if text[end] == '{' else -1
                if depth == 0:
                    yield match.start(), text[start:end]
                    break


def numeric(text):
    """Read the latest explicit scalar answer, excluding later explanatory lines."""
    text = unformat(final_text(text)).replace(",", "").replace('\N{MINUS SIGN}', '-')
    # Explicit final-answer markers take precedence over later explanatory numbers.
    candidates = list(boxed_answers(text))
    markers = re.compile(r'####[ \t]*|\b(?:final\s+(?:numeric\s+)?)?answer[ \t]*[:：][ \t]*', re.I)
    for match in markers.finditer(text):
        tail = text[match.end():].lstrip()
        tail = re.sub(r'(?i)^<(?:final\s+)?(?:numeric\s+)?answer>[ \t\r\n]*', '', tail)
        if re.match(r'(?i)(?:step|case|option)\b|\d+[.)]\s+(?:calculate|identify|determine|start|subtract|add|multiply|divide|sum|solve|convert|confirm)\b', tail):
            continue  # Markdown headings are not GSM8K answer delimiters.
        tail = re.sub(r'(?i)^(?:final\s+)?(?:numeric\s+)?answer[ \t]*[:：]?[ \t\r\n]*', '', tail)
        body = tail.split('\n', 1)[0]
        if re.search(r'\d', body):
            candidates.append((match.start(), body))
    explicit = bool(candidates)
    if explicit:
        text = max(candidates, key=lambda item: item[0])[1]
    text = re.sub(r'\\(?:text|mathrm|mathbf)\{([^{}]*)\}', r'\1', text)
    text = re.sub(r"\\(?:d?frac)\{([-+]?\d+(?:\.\d+)?)\}\{([-+]?\d+(?:\.\d+)?)\}", r"\1/\2", text)
    text = re.sub(r'\\(?:left|right)|\\[,!; ]', '', text)
    text = re.sub(r'([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:\\times|×)\s*10\s*\^\s*\{?([-+]?\d+)\}?', r'\1e\2', text)
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:\s*/\s*[-+]?(?:\d+(?:\.\d*)?|\.\d+))?'
    # On an explicit answer line an equality's right-hand side is the answer.
    if explicit and '=' in text:
        text = text.rsplit('=', 1)[-1]
    matches = list(re.finditer(number, text))
    if not matches:
        return None
    direct = re.match(r'^[\s$\\({]*[-+]?(?:\d|\.\d)', text)
    match = matches[0] if explicit and direct else matches[-1]
    try:
        value = match.group().replace(' ', '')
        if '/' in value:
            numerator, denominator = value.split('/')
            return Fraction(numerator) / Fraction(denominator)
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        return None


def choice(text, allowed='ABCD'):
    """Read the final unambiguous choice without consulting the reference answer.

    A mapping enables exact/unique option-text matching after explicit answer
    cues. Word mentions and bare enumerated option lists are not predictions.
    Numeric punctuation, negation, and mathematical operators are preserved.
    """
    from collections.abc import Mapping
    import unicodedata

    text = unicodedata.normalize('NFKC', unformat(final_text(text)))
    options = allowed if isinstance(allowed, Mapping) else None
    letters = ''.join(allowed)
    alphabet = re.escape(letters.upper())

    def unwrap(body):
        body = body.strip()
        previous = None
        while body != previous:
            previous = body
            body = re.sub(r'\\(?:text|mathrm|mathbf|textbf)\{([^{}]*)\}', r'\1', body)
        return re.sub(r'^\s*(?:\$+|\\\(|\\\[)', '', body).strip()

    def tokens(body):
        body = unicodedata.normalize('NFKC', unwrap(str(body))).casefold()
        body = body.replace('−', '-').replace('–', '-').replace('’', "'")
        body = body.strip(' \t\r\n"\'`$').rstrip('.!。')
        # Keep signs, decimal points, fractions and parentheses; QA normalization
        # would incorrectly collapse -1/1, 1.6/16, and "not X"/"X".
        return tuple(re.findall(r'\w+|[^\w\s]', body))

    def option_text(body):
        if options is None:
            return None
        body = body.strip().split('\n', 1)[0]
        value = tokens(body)
        exact = [label for label, option in options.items() if tokens(option) == value and value]
        if exact:
            return exact[0] if len(exact) == 1 else None
        # Allow an exact option followed by an explicit explanatory clause,
        # never a match somewhere in arbitrary reasoning or another option.
        prefix = re.split(r'(?i)\s*(?:[,;]|[—–]|\s+-\s+)\s*(?:because|since|as\b)|\s+because\b', body, maxsplit=1)[0]
        if prefix == body:
            return None
        matches = [label for label, option in options.items() if tokens(option) == tokens(prefix)]
        return matches[0] if len(matches) == 1 else None

    def answer_body(body):
        body = unwrap(body)
        body = re.sub(r'(?i)^(?:(?:therefore|thus|hence)\s*[:,]?\s*)', '', body)
        body = re.sub(r'(?i)^(?:the\s+)?(?:option|choice|letter)\s+', '', body)
        direct = re.fullmatch(rf'[\[({{]?([{alphabet}])[\])}}]?[.!]?', body.split('\n', 1)[0].strip(), re.I)
        if direct:
            return direct[1].upper()
        # First honor a full option text. E.g. option C may be "A statistical
        # test"; the article A must not be mistaken for an option letter.
        if options is not None:
            exact = [label for label, value in options.items() if tokens(value) == tokens(body.split('\n', 1)[0])]
            if len(exact) > 1:
                return None
        match_text = option_text(body)
        if match_text is not None:
            return match_text
        match = re.match(rf'([\[({{]?)([{alphabet}])([\])}}]?)(?=$|[\s.,:;、。!$])', body, re.I)
        if not match:
            return None
        remainder = body[match.end():].lstrip()
        if re.match(rf'(?i)^(?:(?:or|and)\s+[{alphabet}]\b|[,/]\s*[{alphabet}]\b|[+&/])', remainder):
            return None
        qualification = remainder.lstrip(' ,:;—–-()')
        if re.match(r'(?i)^(?:is\s+)?(?:not\b|incorrect\b|wrong\b|false\b)', qualification):
            return None
        # A bare article followed by arbitrary prose is not a chosen letter.
        if not match[1] and not match[3] and remainder and remainder[0] not in '.,:;。!—–-(':
            if not re.match(r'(?i)^(?:because|since|followed by\b|is\s+(?:the\s+)?(?:correct|right|best)\b)', remainder):
                return None
        # Lowercase "a" is usually an article, not an explicit option label.
        if match[2].islower() and not match[1] and remainder and remainder[0] not in '.,:;。!—–-(':
            if not re.match(r'(?i)^(?:because|since)\b', remainder):
                return None
        return match[2].upper()

    text = unwrap(text)
    candidates = []
    cue = re.compile(
        r'\b(?:(?:final|correct|best)\s+)?(?:answer|option|choice)'
        r'(?:[ \t]*[:：=]|[ \t]+is\b[ \t]*[:：=]?|[ \t]*$)[ \t\r\n]*',
        re.I | re.M)
    seen_cue = False
    for match in cue.finditer(text):
        seen_cue = True
        body = text[match.end():]
        # Echoed formatting instructions are not answers or final refusals.
        if re.match(r'(?i)^(?:followed by|<[^>]*answer|in the format|LETTER\b)', body):
            continuation = body.partition('\n')[2].strip()
            # A format echo followed by one answer is recoverable, but a full
            # enumerated option list must never yield its first item as a choice.
            listed = re.findall(rf'(?m)^\s*[{alphabet}][.)]\s+', continuation)
            if not continuation or len(listed) > 1:
                continue
            body = continuation
        answer = answer_body(body)
        prefix = text[:match.start()].rsplit('\n', 1)[-1]
        strong = (not prefix.strip(' #\t') or
                  re.search(r'(?i)\b(?:final|correct|best)\s+', match[0]) or
                  re.search(r'(?i)\b(?:the|my|our)\s*$', prefix))
        if answer is not None or (strong and body.strip()):
            candidates.append((match.start(), answer))

    # Explicit reverse declarations: "Option C is the correct answer".
    reverse = re.compile(rf'\b(?:option\s+|choice\s+)?([{alphabet}])\s+'
                         r'(?:is|would be)\s+(?:the\s+)?(?:correct|right|best)\s+'
                         r'(?:answer|option|choice)\b', re.I)
    for match in reverse.finditer(text):
        prefix = text[max(0, match.start() - 20):match.start()]
        if re.search(r'(?i)\b(?:not|whether|if)\s*$', prefix):
            continue
        candidates.append((match.end(), match[1].upper()))
    letter_cue = re.compile(r'\b(?:the\s+)?letter\s+of\s+(?:our|the|my)\s+(?:chosen\s+)?'
                            r'(?:option|choice)\s+is\s*[:：]?\s*', re.I)
    for match in letter_cue.finditer(text):
        candidates.append((match.start(), answer_body(text[match.end():])))
    for position, body in boxed_answers(text):
        candidates.append((position, answer_body(body)))

    if seen_cue:
        arrow = re.search(r'(?:→|->|=>)\s*([^\n]+)$', text)
        if arrow:
            arrow_answer = answer_body(arrow[1])
            if arrow_answer is not None:
                candidates.append((arrow.start(), arrow_answer))
    last = text.rstrip().rsplit('\n', 1)[-1].strip()
    standalone = re.fullmatch(rf'\(?([{alphabet}])\)?\.?', last, re.I)
    if standalone:
        candidates.append((text.rfind(last), standalone[1].upper()))
    if candidates:
        return max(candidates, key=lambda item: item[0])[1]
    # A complete response consisting only of a unique option text is also an
    # answer. This does not search arbitrary reasoning or the supplied option list.
    return option_text(text) if '\n' not in text.strip() else None


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def qa_score(prediction, answers, *, hotpot=False, empty_match=False):
    p = normalize(prediction)
    em, f1 = 0.0, 0.0
    for answer in answers:
        a = normalize(answer)
        em = max(em, float(p == a))
        if empty_match and not p and not a:
            f1 = 1.0
        if (
            hotpot
            and (p in ("yes", "no", "noanswer") or a in ("yes", "no", "noanswer"))
            and p != a
        ):
            continue
        overlap = sum((Counter(p.split()) & Counter(a.split())).values())
        if overlap:
            f1 = max(f1, 2 * overlap / (len(p.split()) + len(a.split())))
    return {"em": em, "f1": f1}


def score(example, prediction, *, qa_answer_line=False):
    name, target = example.metadata["benchmark"], example.target
    if name in ("math500", "math"):
        from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig

        gold = ("$" + target["answer"] + "$") if "answer" in target else target["response"]
        configs = [LatexExtractionConfig(), ExprExtractionConfig()]
        return {"accuracy": float(verify(parse(gold, extraction_config=configs),
                                        parse(final_text(prediction), extraction_config=configs)))}
    if name == 'gsm8k':
        result = numeric(prediction)
        return {
            "accuracy": float(
                result is not None and result == numeric(str(target["answer"]))
            )
        }
    if name in ("arc", "mmlu-redux"):
        return {"accuracy": float(choice(prediction, example.task.inputs.get("choices", "ABCD")) == target["answer"])}
    if name in ("hotpotqa", "musique", "qasper"):
        prediction = final_text(prediction)
        if qa_answer_line:
            answers = re.findall(r"^[ \t]*(?:\*\*)?Answer[ \t]*:(?:\*\*)?[ \t]*([^\n]*)",
                                 prediction, re.I | re.M)
            prediction = answers[-1].strip().strip('*').strip() if answers else prediction
        result = qa_score(
            prediction,
            target["answers"],
            hotpot=name == "hotpotqa",
            empty_match=name == "musique",
        )
        return result
    if name in ("humaneval", "mbpp"):
        from .code import score_code

        return score_code(name, target, prediction)
    raise ValueError(f"Unknown benchmark: {name}")


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "not_applicable":
            continue
        groups[row["benchmark"]].append(row)
        for field in ("subject", "hops"):
            if row.get(field) is not None:
                groups[f"{row['benchmark']}/{field}={row[field]}"].append(row)
    result = {}
    for group, samples in groups.items():
        name = samples[0]["benchmark"]
        if name in ("humaneval", "mbpp"):
            keys = ("pass@1", "base_pass@1")
        elif name in ("hotpotqa", "musique", "qasper"):
            keys = ("em", "f1")
        else:
            keys = ("accuracy",)
        result[group] = dict(
            count=len(samples),
            errors=sum(r["status"] == "error" for r in samples),
            **{
                key: sum(r["metrics"].get(key, 0) for r in samples) / len(samples)
                for key in sorted(keys)
            },
        )
    return result
