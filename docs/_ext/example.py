"""Run each Python example and render its output and optional figure."""

import contextlib
import hashlib
import io
from html import escape
from pathlib import Path

from docutils import nodes
from docutils.parsers.rst import directives
from sphinx.util.docutils import SphinxDirective


class Example(SphinxDirective):
    has_content = True
    option_spec = {
        "plot": directives.unchanged_required,
        "figure": directives.unchanged_required,
        "caption": directives.unchanged_required,
    }

    def run(self):
        code = "\n".join(self.content)
        space, printed = {"__name__": "example"}, io.StringIO()
        try:
            with contextlib.redirect_stdout(printed):
                exec(compile(code, self.get_location(), "exec"), space)
        except Exception as error:
            raise self.error(f"The example failed: {error!r}") from error

        result = [self.code(code)]
        text = printed.getvalue().rstrip()
        if text:
            output = nodes.literal_block(text, text, language="text")
            result.append(nodes.container("", output, classes=["output"]))
        if "plot" in self.options:
            result.insert(0, self.draw(space))
        return result

    def code(self, text):
        block = nodes.literal_block(text, text, language="python")
        self.set_source_info(block)
        return block

    def draw(self, space):
        import figures

        self.env.note_dependency(figures.__file__)
        svg = figures.svg(getattr(figures, self.options["figure"]), space)
        key = hashlib.sha256(svg).hexdigest()[:8]
        name = f"{self.env.docname.replace('/', '-')}-{key}.svg"
        folder = Path(self.env.app.outdir) / "_images"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(svg)
        up = "../" * self.env.docname.count("/")
        width, height = figures.size(svg)
        caption = self.options.get("caption", "")
        html = (f'<figure><img src="{up}_images/{name}" width="{width}" height="{height}" '
                f'alt="{plain(self.options["plot"])}">'
                + (f"<figcaption>{plain(caption)}</figcaption>" if caption else "") + "</figure>")
        return nodes.raw("", html, format="html")


def plain(text):
    return escape(" ".join(text.split()), quote=True)


def setup(app):
    app.add_directive("example", Example)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
