"""Chat template tests (jinja2 only, same tojson as transformers). Run: python3 -m unittest tests/test_template.py"""
import json
import os
import unittest

import jinja2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def render(messages, tools=None, add_generation_prompt=False):
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    t = env.from_string(open(os.path.join(ROOT, "templates", "chat_template.jinja")).read())
    return t.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt)


class TemplateTest(unittest.TestCase):
    def test_default_system(self):
        out = render([{"role": "user", "content": "hi"}], add_generation_prompt=True)
        self.assertTrue(out.startswith("<|im_start|>system\nYou are Dark"))
        self.assertTrue(out.endswith("<|im_start|>assistant\n"))

    def test_custom_system_replaces_default(self):
        out = render([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}])
        self.assertIn("<|im_start|>system\nBe terse.<|im_end|>", out)
        self.assertNotIn("You are Dark", out)

    def test_tools_and_calls(self):
        tools = [{"type": "function", "function": {"name": "web_search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}]
        msgs = [{"role": "user", "content": "find x"},
                {"role": "assistant", "content": "Searching.", "tool_calls": [{"type": "function", "function": {"name": "web_search", "arguments": {"q": "x"}}}]},
                {"role": "tool", "content": "{\"r\": 1}"}, {"role": "tool", "content": "{\"r\": 2}"},
                {"role": "assistant", "content": "Done."}]
        out = render(msgs, tools=tools)
        self.assertIn("<tools>\n{\"type\": \"function\"", out)
        self.assertIn("You are Dark", out)
        self.assertIn("Searching.\n<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"q\": \"x\"}}\n</tool_call><|im_end|>", out)
        self.assertIn("<|im_start|>user\n<tool_response>\n{\"r\": 1}\n</tool_response>\n<tool_response>\n{\"r\": 2}\n</tool_response><|im_end|>", out)

    def test_reasoning_content(self):
        out = render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "A", "reasoning_content": "think"}])
        self.assertIn("<|im_start|>assistant\n<think>\nthink\n</think>\n\nA<|im_end|>", out)


if __name__ == "__main__":
    unittest.main()
