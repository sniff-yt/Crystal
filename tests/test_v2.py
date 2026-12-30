"""Crystal v2 tests that need no GPU or network: template, synthetic data, label masking, tool schemas.
Run: python3 -m unittest tests/test_v2.py   (needs jinja2 and pillow)"""
import json
import os
import random
import sys
import unittest

import jinja2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "kaggle"))
os.environ.setdefault("DRY_RUN", "1")
import train_v2 as T  # noqa: E402


def render(messages, tools=None, add_generation_prompt=False):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    t = env.from_string(open(os.path.join(ROOT, "templates", "chat_template_v2.jinja")).read())
    return t.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)


class TemplateV2(unittest.TestCase):
    def test_default_system_is_crystal(self):
        out = render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
        self.assertTrue(out.startswith("<|im_start|>system\nYou are Crystal"))
        self.assertTrue(out.endswith("<|im_start|>assistant\n"))

    def test_image_parts_user_and_tool(self):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "what is this?"}]},
                {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "browser_screenshot", "arguments": {}}}]},
                {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "data:"}}, {"type": "text", "text": "elements"}]}]
        out = render(msgs, tools=T.BROWSER_TOOLS)
        self.assertEqual(out.count("<|vision_start|><|image_pad|><|vision_end|>"), 2)
        self.assertIn("<|vision_start|><|image_pad|><|vision_end|>what is this?", out)
        self.assertIn("<tool_response>\n<|vision_start|><|image_pad|><|vision_end|>elements\n</tool_response>", out)
        self.assertIn('"name": "browser_click"', out)

    def test_text_parts_only(self):  # llama-server replaces images with its marker text before templating
        out = render([{"role": "user", "content": [{"type": "text", "text": "<__media__>"}, {"type": "text", "text": "describe"}]}])
        self.assertIn("<__media__>describe", out)

    def test_reasoning_and_system_list(self):
        out = render([{"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                      {"role": "user", "content": "x /think"},
                      {"role": "assistant", "content": "ok", "reasoning_content": "hmm"}])
        self.assertIn("<|im_start|>system\nBe brief.<|im_end|>", out)
        self.assertIn("<think>\nhmm\n</think>\n\nok", out)


class SyntheticData(unittest.TestCase):
    def test_tools_schema_shared(self):
        names = [t["function"]["name"] for t in json.load(open(os.path.join(ROOT, "serve", "agent_tools.json")))]
        for n in ("browser_screenshot", "browser_click", "browser_type", "browser_scroll", "browser_navigate",
                  "run_code", "ask_user", "confirm"):
            self.assertIn(n, names)

    def test_arith_tool_outputs_are_real(self):
        for r in T.gen_arith(40, random.Random(1)):
            m = r["messages"]
            if len(m) == 4:
                code = m[1]["tool_calls"][0]["function"]["arguments"]["code"]
                expect = str(eval(code[len("print("):-1]))
                self.assertIn("stdout:\n" + expect, m[2]["content"])
                self.assertIn(expect, m[3]["content"])
            else:
                self.assertIn("✓", m[1]["content"])

    def test_forms_confirm_before_submit(self):
        for r in T.gen_forms(30, random.Random(2)):
            names = [c["function"]["name"] for m in r["messages"] for c in m.get("tool_calls") or []]
            self.assertIn("confirm", names)
            if "browser_click" in names:
                self.assertLess(names.index("confirm"), names.index("browser_click"))

    def test_code_loop_fix(self):
        problem = "Write a function that returns 1 + 2 + ... + n."
        code = "def total(n):\n    s = 0\n    for i in range(1, n + 1):\n        s += i\n    return s"
        tests = ["assert total(3) == 6", "assert total(1) == 1", "assert total(10) == 55"]
        seen_bug = False
        for seed in range(12):
            r = T.code_loop_example(problem, code, tests, "", random.Random(seed))
            self.assertIsNotNone(r)
            tool_outs = [m["content"] for m in r["messages"] if m["role"] == "tool"]
            self.assertIn("all tests passed", tool_outs[-1])
            if len(tool_outs) == 2:
                seen_bug = True
                self.assertNotIn("exit_code: 0", tool_outs[0])
        self.assertTrue(seen_bug)

    def test_label_mask(self):
        class Tok:
            vocab = {"<|im_start|>": 1, "<|im_end|>": 2, "assistant": 3, "\n": 4}

            def convert_tokens_to_ids(self, t):
                return self.vocab[t]

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": [3, 4]}
            pad_token_id = 0

        class P:
            tokenizer = Tok()
        c = T.Collator(P(), return_tensors="np")
        ids = [1, 9, 4, 7, 2, 1, 3, 4, 8, 8, 2, 1, 9, 4, 7, 2, 1, 3, 4, 5, 2]
        lab = c.mask(ids)
        self.assertEqual([l for l in lab if l != -100], [8, 8, 2, 5, 2])

    def test_prep_image_budget(self):
        from PIL import Image
        for size in ((2400, 1200), (300, 100), (1241, 1754)):
            data, n = T.prep_image(Image.new("RGB", size, "white"))
            w, h = Image.open(__import__("io").BytesIO(data)).size
            self.assertEqual((w % 32, h % 32), (0, 0))
            self.assertLessEqual(n, T.MAX_IMG_TOKENS)
            self.assertGreaterEqual(w * h, 65536)
            self.assertEqual(n, (w // 32) * (h // 32))

    def test_memory_defaults(self):
        self.assertLessEqual(T.MAX_SEQ_LEN, 2048)
        self.assertLessEqual(T.MAX_IMG_TOKENS, 256)
        self.assertEqual(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:True")

    def test_step_down_rows(self):
        from PIL import Image
        import io
        big, n = T.prep_image(Image.new("RGB", (1600, 1200), "white"))
        rows = [{"text": "a", "images": [big], "img_tokens": [n], "n_tokens": 300 + n, "source": "v"},
                {"text": "b", "images": [], "img_tokens": [], "n_tokens": 1500, "source": "t"},
                {"text": "c", "images": [], "img_tokens": [], "n_tokens": 1000, "source": "t"}]
        self.assertEqual([r["text"] for r in T.longest_rows(rows)], ["b", "a", "a"])
        out, dropped = T.step_down_rows(rows, 1536, 192)
        self.assertEqual(dropped, 0)
        a = out[0]
        self.assertLessEqual(a["img_tokens"][0], 192)
        w, h = Image.open(io.BytesIO(a["images"][0])).size
        self.assertEqual(a["img_tokens"][0], (w // 32) * (h // 32))
        self.assertEqual(a["n_tokens"], 300 + a["img_tokens"][0])
        out, dropped = T.step_down_rows(rows, 1200, 192)   # the 1500-token row is skipped, not cut
        self.assertEqual((dropped, [r["text"] for r in out]), (1, ["a", "c"]))


if __name__ == "__main__":
    unittest.main()
