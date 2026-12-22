"""Pack geological source blocks without losing document or table context."""
import logging
import re

logger = logging.getLogger(__name__)

_TOKEN_PARTS = re.compile(r"[A-Za-z0-9]+|[ \t]+|[^\n]|\n")
_SENTENCE_END = re.compile(r"(?<=[。！？!?])(?:[”’」』]?[ \t]*|\n)|(?<=\.)\s+|\n")
_HTML_TABLE = re.compile(r"(<table\b[^>]*>)(.*?)(</table\s*>)", re.I | re.S)
_HTML_ROW = re.compile(r"<tr\b[^>]*>.*?</tr\s*>", re.I | re.S)
_ROWSPAN = re.compile(r"\browspan\s*=\s*(?:\"(\d+)\"|'(\d+)'|(\d+))(?=\s|/?>)", re.I)


def estimate_tokens(text):
    """Estimate source tokens offline, allowing extra space for CJK and punctuation."""
    return sum((len(part) + 2) // 3 if part.isascii() else max(1, len(part.encode("utf-8")) - 1)
               for part in _TOKEN_PARTS.findall(text))


def _pack(parts, limit, measure=len, separator="\n"):
    pending, size = [], 0
    separator_size = measure(separator)
    for part in parts:
        part_size = measure(part)
        if pending and size + separator_size + part_size > limit:
            yield separator.join(pending)
            pending, size = [], 0
        size += part_size + (separator_size if pending else 0)
        pending.append(part)
    if pending:
        yield separator.join(pending)


def _prose_parts(text, fits, limit, measure):
    if fits(text):
        return [text]
    parts = []
    # Keep paragraph breaks and punctuation with the original text.
    paragraphs = re.split(r"(?<=\n\n)", text)
    for paragraph in paragraphs:
        if fits(paragraph):
            parts.append(paragraph)
            continue
        start = 0
        for end in [*(boundary.end() for boundary in _SENTENCE_END.finditer(paragraph)), len(paragraph)]:
            sentence = paragraph[start:end]
            if sentence:
                parts.extend([sentence] if fits(sentence) else _pack(sentence, limit, measure, separator=""))
            start = end
    return list(_pack(parts, limit, measure, separator=""))


def _row_groups(rows):
    """Group rows connected by rowspan; colspan stays inside each original row."""
    groups, start, end = [], 0, 0
    for index, row in enumerate(rows):
        spans = list(_ROWSPAN.finditer(row))
        if len(spans) != len(re.findall(r"\browspan\s*=", row, flags=re.I)):
            return None
        lengths = [int(next(v for v in match.groups() if v is not None)) for match in spans]
        if 0 in lengths:  # HTML rowspan=0 extends to the end of its row group.
            return None
        end = max(end, index + max(lengths, default=1))
        if index + 1 == end:
            groups.append("\n".join(rows[start:end]))
            start = end
    return groups if start == len(rows) else None


def _html_table_rows(body):
    table = _HTML_TABLE.search(body)
    if not table or len(re.findall(r"<table\b", body, flags=re.I)) != 1:
        return None
    opening, content, closing = table.groups()
    # Preserve the table caption, column definitions, headers and footer verbatim.
    leading = re.match(r"(?:\s*<(caption|colgroup)\b[^>]*>.*?</\1\s*>)*", content, flags=re.I | re.S)
    decorations, content = leading[0], content[leading.end():]
    header = re.match(r"\s*<thead\b[^>]*>(.*?)</thead\s*>", content, flags=re.I | re.S)
    footer = re.search(r"\s*<tfoot\b[^>]*>.*?</tfoot\s*>\s*$", content, flags=re.I | re.S)
    end = footer.start() if footer else len(content)
    row_markup = content[header.end() if header else 0:end]
    rows = _HTML_ROW.findall(row_markup)
    remainder = re.sub(r"</?tbody\b[^>]*>", "", _HTML_ROW.sub("", row_markup), flags=re.I)
    if not rows or remainder.strip() or len(re.findall(r"<tbody\b", row_markup, flags=re.I)) > 1:
        return None
    # An implicit header is safe to repeat only when it spans no body rows.
    header_markup = header[0] if header else ""
    if not header:
        header_count = 0
        for row in rows:
            if not re.search(r"<th\b", row, re.I) or re.search(r"<td\b", row, re.I):
                break
            header_count += 1
        if header_count:
            if _row_groups(rows[:header_count]) is None:
                return None
            header_markup = "<thead>" + "\n".join(rows[:header_count]) + "</thead>"
            rows = rows[header_count:]
    elif _row_groups(_HTML_ROW.findall(header[1])) is None:
        return None
    groups = _row_groups(rows)
    if not groups:
        return None
    prefix = body[:table.start()] + opening + decorations + header_markup + "<tbody>"
    suffix = "</tbody>" + (footer[0] if footer else "") + closing + body[table.end():]
    return prefix, groups, suffix


def _markdown_table_rows(body):
    lines = body.splitlines()
    for index, line in enumerate(lines[1:], 1):
        cells = line.strip().strip("|").split("|")
        if "|" in lines[index - 1] and all(re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells):
            # A caption preceding the header and any trailing footnotes travel with each row group.
            end = index + 1
            while end < len(lines) and "|" in lines[end] and lines[end].strip():
                end += 1
            if end > index + 1:
                return "\n".join(lines[:index + 1]) + "\n", lines[index + 1:end], "\n" + "\n".join(lines[end:])
    return None


def _source_label(block):
    source = block.get("source") or {}
    label = f"[block_id={block['block_id']}"
    if source.get("page_index") is not None:
        label += f" page={source['page_index'] + 1}"
    if source.get("start_line") is not None:
        label += f" lines={source['start_line']}-{source.get('end_line', source['start_line'])}"
    return label + "]\n"


def build_extraction_units(documents, max_chars=6000, *, max_tokens=6000):
    """Group short blocks within a section and split only at usable evidence boundaries.

    Budgets include the repeated source labels. A table that cannot safely be
    partitioned, or a single oversized row group, is emitted intact and logged.
    """
    if max_chars < 1 or max_tokens < 1:
        raise ValueError("Extraction budgets must be positive")

    # Normalize both limits to a common scale for packing. The max is subadditive
    # over blocks, which makes the accumulated size a conservative estimate.
    def measure(text):
        return max(len(text) * max_tokens, estimate_tokens(text) * max_chars)

    budget = max_chars * max_tokens
    units = []
    for document in documents:
        section = None
        entries = []
        prefix = ""

        def flush():
            units.extend(prefix + part for part in _pack(entries, budget - measure(prefix), measure, "\n\n"))
            entries.clear()

        for block in document["blocks"]:
            body = block["text"]
            if not body.strip():
                continue
            path = tuple(block.get("section_path") or ())
            if path != section or block["type"] == "heading":
                flush()
                section = path
                prefix = f"报告：{document['name']}\n章节：{' / '.join(path) or '正文'}\n"
            label = _source_label(block)
            available = budget - measure(prefix) - measure(label)
            if available < measure("地"):
                logger.warning("Source labels for block %s exhaust the extraction budget", block["block_id"])
                available = budget
            if block.get("footnotes") and block["footnotes"] not in body:
                body += "\n" + block["footnotes"]
            if block["type"] == "table":
                flush()
                parts = [body]
                if measure(body) > available:
                    layout = _html_table_rows(body) or _markdown_table_rows(body)
                    if layout:
                        head, rows, foot = layout
                        row_budget = available - measure(head) - measure(foot)
                        parts = [head + part + foot for part in _pack(rows, row_budget, measure)]
                for part in parts:
                    if measure(part) > available:
                        logger.warning("Table block %s exceeds the extraction budget as an atomic row group", block["block_id"])
                    units.append(prefix + label + part)
            else:
                entries.extend(label + part for part in _prose_parts(body, lambda text: measure(text) <= available,
                                                                     available, measure))
        flush()
    return units
