"""Build the website with: python -m sphinx -W -b html docs docs/_build/html"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE / "_ext"), str(HERE / "_examples")]

import tensoreeg  # noqa: E402

project = "TensorEEG-py"
author = "Yiming Shen"
copyright = "2026, " + author
version = release = tensoreeg.__version__

extensions = ["example", "sphinx.ext.autodoc", "sphinx.ext.napoleon"]
exclude_patterns = ["_build", "*.md"]
templates_path = ["_templates"]
nitpicky = True
napoleon_use_param = False

autodoc_member_order = "bysource"
autodoc_typehints = "none"
napoleon_google_docstring = False
napoleon_use_rtype = False
python_display_short_literal_types = True
add_module_names = False

html_theme = "basic"
html_title = "TensorEEG-py"
html_baseurl = "https://yiming-s.github.io/TensorEEG-py/"
html_static_path = ["_static"]
html_extra_path = ["DA4BCI-LICENSE.txt"]
html_css_files = ["style.css"]
html_js_files = [("site.js", {"defer": "defer"})]
html_copy_source = False
html_show_sourcelink = False
html_use_index = False
html_domain_indices = False
html_show_sphinx = False
pygments_style = "friendly"
html_context = {
    "archive": "https://doi.org/10.5281/zenodo.25779242",
    "repository": "https://github.com/Yiming-S/TensorEEG-py",
    "structured_data": json.dumps({
        "@context": "https://schema.org",
        "@type": "SoftwareSourceCode",
        "name": "TensorEEG-py",
        "description": "Simulate EEG trials, augment covariance matrices and measure how synthetic samples differ from their source data.",
        "url": html_baseurl,
        "codeRepository": "https://github.com/Yiming-S/TensorEEG-py",
        "programmingLanguage": "Python",
        "version": release,
        "license": "https://opensource.org/license/mit",
        "sameAs": ["https://doi.org/10.5281/zenodo.25779242"],
        "author": [
            {"@type": "Person", "name": "Yiming Shen", "sameAs": "https://orcid.org/0009-0004-6282-3755"},
        ],
    }, indent=1),
}


def write_sitemap(app, error):
    """List every page except the search page for search engines."""
    if error or app.builder.name != "html":
        return
    pages = sorted(app.env.found_docs)
    urls = "".join(f"<url><loc>{html_baseurl}{'' if p == 'index' else p + '.html'}</loc></url>\n" for p in pages)
    (Path(app.outdir) / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}</urlset>\n', encoding="utf-8")
    # GitHub Pages leaves out folders that start with an underscore without this file.
    (Path(app.outdir) / ".nojekyll").touch()


def description(app, pagename, templatename, context, doctree):
    """Give the template the description of the page and its canonical address."""
    found = re.search(r'<meta content="([^"]*)" name="description"', context.get("metatags", ""))
    context["description"] = found.group(1) if found else ""
    if pagename == "index":
        context["pageurl"] = html_baseurl


def format_api(app, what, name, obj, options, lines):
    """Use the public import path and normalize TeX in raw docstrings."""
    for i, line in enumerate(lines):
        line = re.sub(r"tensoreeg\.(spd|augmentation|simulation)\.", "tensoreeg.", line)
        line = line.replace(":func:`_filter_group`", "``_filter_group``")
        lines[i] = line.replace(r"\\", "\\")


def setup(app):
    app.connect("autodoc-process-docstring", format_api)
    for page in ("index.rst", "cite.rst"):
        if release not in (HERE / page).read_text(encoding="utf-8"):
            raise RuntimeError(f"Update {page} for version {release} before publishing.")
    app.connect("build-finished", write_sitemap)
    app.connect("html-page-context", description)
