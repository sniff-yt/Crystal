#!/usr/bin/env python3
"""
Crystal v2 browser tool - Playwright executor for the browser_* tools in serve/agent_tools.json.

*** UNTESTED STUB. It has not been run against a real browser or a trained Crystal v2 model yet. ***

Your agent loop sends Crystal the tools from agent_tools.json. When the model answers with a tool call
named browser_*, pass it to BrowserTool.dispatch(name, arguments) and send the returned content back as
the tool message. ask_user and confirm are NOT handled here: your app must show those to the person
(the model is trained to call confirm before submitting forms, paying, or changing accounts).

Coordinates follow training: x, y are 0-1000 relative to the last screenshot (0,0 top-left).
Screenshots come back as OpenAI-style content parts: a text part with the element list ([1], [2], ...)
and an image_url part (data: URL). Whether llama-server accepts images inside role "tool" messages is
untested; if it does not, put the screenshot in a user message right after the tool message.

Setup:  pip install playwright && python -m playwright install --with-deps chromium
Try:    python serve/browser_tool.py https://example.com
"""
import base64
import json
import sys

ELEMENTS_JS = r"""
() => {
  const sel = 'a, button, input, select, textarea, [role=button], [role=link], [role=checkbox], [role=tab], [onclick]';
  const out = [];
  let i = 0;
  for (const el of document.querySelectorAll(sel)) {
    const r = el.getBoundingClientRect();
    const st = getComputedStyle(el);
    if (r.width < 2 || r.height < 2 || st.visibility === 'hidden' || st.display === 'none') continue;
    if (r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
    i += 1;
    el.setAttribute('data-crystal-id', String(i));
    const text = (el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('title') || '').trim().replace(/\s+/g, ' ').slice(0, 80);
    const bits = [el.tagName.toLowerCase()];
    if (text) bits.push('"' + text + '"');
    for (const k of ['type', 'placeholder', 'name']) { const v = el.getAttribute(k); if (v) bits.push(k + '="' + v.slice(0, 40) + '"'); }
    out.push('[' + i + '] ' + bits.join(' '));
    if (i >= 60) break;
  }
  return out;
}
"""


class BrowserTool:
    def __init__(self, headless=True, width=1280, height=800):
        self.headless, self.width, self.height = headless, width, height
        self._pw = self._browser = self.page = None

    def start(self):
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        self.page = self._browser.new_page(viewport={"width": self.width, "height": self.height})
        return self

    def close(self):
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    # ---------------------------------------------------------------- helpers
    def _px(self, x, y):
        return float(x) / 1000.0 * self.width, float(y) / 1000.0 * self.height

    def _el(self, element):
        eid = str(element).strip().strip("[]")
        return self.page.locator('[data-crystal-id="%s"]' % eid).first

    # ---------------------------------------------------------------- tools
    def screenshot(self):
        elems = self.page.evaluate(ELEMENTS_JS)
        png = self.page.screenshot(type="png")
        text = "Page: %s (%s)\nInteractive elements:\n%s" % (self.page.title(), self.page.url, "\n".join(elems) or "(none found)")
        return [{"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode()}}]

    def click(self, x=None, y=None, element=None):
        if element:
            self._el(element).click(timeout=10000)
            return "Clicked %s." % element
        if x is None or y is None:
            return "error: give x and y (0-1000) or an element id"
        px, py = self._px(x, y)
        self.page.mouse.click(px, py)
        return "Clicked at (%d, %d)." % (int(x), int(y))

    def type(self, text, element=None, x=None, y=None, press_enter=False):
        if element:
            loc = self._el(element)
            tag = loc.evaluate("e => e.tagName.toLowerCase()")
            if tag == "select":
                loc.select_option(label=text)
            else:
                loc.fill(text, timeout=10000)
        else:
            if x is not None and y is not None:
                self.page.mouse.click(*self._px(x, y))
            self.page.keyboard.type(text)
        if press_enter:
            self.page.keyboard.press("Enter")
        return "Typed into %s." % (element or "the focused field")

    def scroll(self, direction, amount=600):
        dx, dy = {"up": (0, -amount), "down": (0, amount), "left": (-amount, 0), "right": (amount, 0)}.get(direction, (0, amount))
        self.page.mouse.wheel(dx, dy)
        return "Scrolled %s %d px." % (direction, amount)

    def navigate(self, url):
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        self.page.goto(url, wait_until="domcontentloaded", timeout=30000)
        return "Opened %s" % self.page.url

    def dispatch(self, name, arguments):
        """name: tool name from the model; arguments: dict or JSON string. Returns tool message content."""
        args = json.loads(arguments) if isinstance(arguments, str) else dict(arguments or {})
        fn = {"browser_screenshot": self.screenshot, "browser_click": self.click, "browser_type": self.type,
              "browser_scroll": self.scroll, "browser_navigate": self.navigate}.get(name)
        if fn is None:
            return "error: %s is not a browser tool (ask_user/confirm must be answered by the person)" % name
        try:
            return fn(**args)
        except Exception as e:
            return "error: %s" % str(e)[:300]


if __name__ == "__main__":
    b = BrowserTool().start()
    try:
        print(b.dispatch("browser_navigate", {"url": sys.argv[1] if len(sys.argv) > 1 else "https://example.com"}))
        shot = b.dispatch("browser_screenshot", {})
        print(shot[0]["text"] if isinstance(shot, list) else shot)
    finally:
        b.close()
