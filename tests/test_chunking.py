import unittest

from agent_modeling.documents.chunking import build_extraction_units, estimate_tokens
from agent_modeling.documents.parser import plain_text_documents
from agent_modeling.fusion import text_sources


class ChunkingTests(unittest.TestCase):
    def table_units(self, text, *, footnotes="", max_chars=290):
        block = {"type": "table", "text": text, "footnotes": footnotes, "block_id": "b_table",
                 "section_path": ["地层"], "source": {"page_index": 2}}
        return build_extraction_units([{"name": "报告", "blocks": [block]}], max_chars=max_chars)

    def test_document_and_section_boundaries_through_plain_text_entry(self):
        text = "--- A ---\n第一章 地层\n1.1 甲组\n甲组厚度20米。\n\n1.2 乙组\n乙组厚度35米。\n--- B ---\n第一章 地层\n丙组厚度40米。"
        documents = plain_text_documents(text)
        self.assertEqual([doc["name"] for doc in documents], ["A", "B"])
        units = build_extraction_units(documents)
        alpha = next(unit for unit in units if "甲组厚度" in unit)
        beta = next(unit for unit in units if "乙组厚度" in unit)
        gamma = next(unit for unit in units if "丙组厚度" in unit)
        self.assertIn("第一章 地层 / 1.1 甲组", alpha)
        self.assertNotIn("乙组厚度", alpha)
        self.assertIn("第一章 地层 / 1.2 乙组", beta)
        self.assertNotIn("报告：A", gamma)
        evidence = next(block for block in text_sources(None, text) if "丙组厚度" in block["quote"])
        self.assertIn(evidence["block_id"], gamma)
        self.assertEqual(evidence["source"]["start_line"], 10)

    def test_sentence_and_token_budget_preserve_source_text(self):
        sentences = ["甲组灰岩厚度为20.5米。", "本组上覆白云岩。", "底部泥岩连续分布。"] * 9
        block = {"type": "paragraph", "text": "".join(sentences), "block_id": "b1",
                 "section_path": ["甲组"], "source": {"start_line": 12, "end_line": 14}}
        units = build_extraction_units([{"name": "报告", "blocks": [block]}], max_tokens=100)
        self.assertGreater(len(units), 1)
        content = [unit.split("lines=12-14]\n", 1)[1] for unit in units]
        self.assertEqual("".join(content), block["text"])
        self.assertTrue(all(part.endswith("。") for part in content))
        self.assertTrue(all(estimate_tokens(unit) <= 100 for unit in units))
        self.assertTrue(all("章节：甲组" in unit for unit in units))

    def test_markdown_rows_repeat_title_header_and_footnotes(self):
        rows = [f"| 地层{index} | {'岩性' * 22} |" for index in range(8)]
        units = self.table_units("地层表\n| 地层 | 岩性 |\n| --- | --- |\n" + "\n".join(rows),
                                 footnotes="数据来源：原始报告。", max_chars=180)
        self.assertGreater(len(units), 1)
        self.assertTrue(all("地层表" in unit and "| 地层 | 岩性 |" in unit
                            and "原始报告" in unit and "page=3" in unit for unit in units))
        self.assertTrue(all(sum(row in unit for unit in units) == 1 for row in rows))

    def test_markdown_parser_attaches_adjacent_caption_and_note(self):
        text = "## 地层\n表 1 地层统计\n\n| 组 | 厚度 |\n| --- | --- |\n| 甲组 | 20 |\n\n单位：米\n\n其余正文。"
        blocks = plain_text_documents(text)[0]["blocks"]
        table = next(block for block in blocks if block["type"] == "table")
        self.assertTrue(table["text"].startswith("表 1 地层统计"))
        self.assertEqual(table["footnotes"], "单位：米")
        self.assertEqual((table["source"]["start_line"], table["source"]["end_line"]), (2, 8))
        self.assertEqual(blocks[-1]["text"], "其余正文。")

    def test_html_keeps_connected_rows_and_repeats_header(self):
        merged = '<tr><td rowspan="2">甲组</td><td>20米</td></tr><tr><td>35米</td></tr>'
        other = ''.join(f'<tr><td>地层 {i}</td><td>{"岩性" * 22}</td></tr>' for i in range(6))
        units = self.table_units('<table><caption>地层表</caption><thead><tr><th>地层</th><th>厚度</th></tr></thead>'
                                 '<tbody>' + merged + other + '</tbody></table>', footnotes="单位：米")
        self.assertGreater(len(units), 1)
        self.assertTrue(all("<th>厚度</th>" in unit and "单位：米" in unit and unit.count("</table>") == 1
                            for unit in units))
        first = next(unit for unit in units if "20米" in unit)
        self.assertIn("35米", first)
        self.assertEqual(sum("35米" in unit for unit in units), 1)
