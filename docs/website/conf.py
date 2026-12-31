"""
Settings of Sphinx for the documentation website. Build it with docs/website/build.py, which makes the source folder.
"""
import os
import re

WEBSITE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(WEBSITE))

# ---- Project ----
project = 'PyFLEXTRKR'
author = 'Zhe Feng and the PyFLEXTRKR developers'
copyright = author
# The version is read from the file, so that the package does not have to be installed
with open(os.path.join(REPO, 'pyflextrkr', '_version.py'), encoding='utf-8') as f:
    release = re.search(r"__version__ = ['\"]([^'\"]*)['\"]", f.read()).group(1)
version = release

extensions = [
    'myst_parser',              # Markdown pages
    'autoapi.extension',        # function reference from the source code, without importing it
    'sphinx.ext.napoleon',      # docstrings with "Args:" and "Returns:"
    'sphinxcontrib.mermaid',    # flowcharts
    'sphinx_copybutton',        # copy button on the code blocks
]

# ---- Markdown pages: written for GitHub, so read them the same way ----
myst_enable_extensions = ['attrs_inline', 'dollarmath']     # dollarmath: $...$ in the text
myst_heading_anchors = 5
myst_fence_as_directive = ['mermaid', 'math']               # ```math blocks, as on GitHub
# GitHub accepts headings that skip a level; and code blocks of a language that Pygments does not know are shown as plain text
suppress_warnings = ['myst.header', 'misc.highlighting_failure']

# ---- Function reference ----
autoapi_dirs = [os.path.join(REPO, 'pyflextrkr')]
autoapi_root = 'api'
autoapi_add_toctree_entry = False
autoapi_member_order = 'bysource'
autoapi_options = ['members', 'undoc-members', 'show-module-summary']
autoapi_python_class_content = 'both'

# ---- Look ----
html_theme = 'pydata_sphinx_theme'
html_title = 'PyFLEXTRKR'
html_static_path = [os.path.join(WEBSITE, '_static')]
html_css_files = ['custom.css']
html_show_sourcelink = False
html_theme_options = {
    'github_url': 'https://github.com/FlexTRKR/PyFLEXTRKR',
    'header_links_before_dropdown': 8,
    'show_toc_level': 2,
    'navigation_with_keys': False,
    'footer_start': ['copyright'],
    'footer_end': [],
}
# These pages have no side menu: it would be empty
html_sidebars = {'index': [], 'UserGuide': [], 'AnalysisGallery': []}

SECTION = re.compile(r'^(\s*)(Args|Arguments|Parameters|Returns|Raises|Yields)( \([\w ]+\))?:\s*$')
# An item after its conversion: name (type):
RETURNED = re.compile(r'^(\s*)([*\w][\w\s,.*\[\]/\-]*?) \((.*)\):$')
ITEM = re.compile(r'^(\s*)([*\w][\w\s,.*\[\]/\-]*?):\s+(\S.*)$')


def list_returns(lines):
    """
    Write the Returns section as a list, one entry per returned variable (napoleon reads all of them as one).

    Args:
        lines: list of strings
            Lines of the docstring after convert_docstring, changed in place.

    Returns:
        None
    """
    start = next((i for i, line in enumerate(lines) if line.strip() == 'Returns:'), None)
    if start is None:
        return
    section_indent = len(lines[start]) - len(lines[start].lstrip())
    # The section ends at the first line that is not indented more than its heading
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > section_indent):
        end += 1
    body = [line for line in lines[start + 1:end] if line.strip()]
    items = [RETURNED.match(line) for line in body]
    if not body or not items[0]:
        return
    item_indent = len(items[0].group(1))
    out = ['', '.. rubric:: Returns', '']
    for line, item in zip(body, items):
        if item and len(item.group(1)) == item_indent:
            out.append(f'* ``{item.group(2)}: {item.group(3)}``')
        else:
            # The description, all its lines with the indent of the list entry
            out.append('  ' + line.strip())
    lines[start:end] = out + ['']


def convert_docstring(app, what, name, obj, options, lines):
    """
    Turn the docstring style of the code into the Google style that napoleon reads.

    The code has the type after the name and the description on the next line:
        name: type
            Description
    Google style is:
        name (type):
            Description

    Args:
        app, what, name, obj, options:
            Arguments of the Sphinx event autodoc-process-docstring (not used).
        lines: list of strings
            Lines of the docstring, changed in place.

    Returns:
        None
    """
    in_section, item_indent = False, None
    for i, line in enumerate(lines):
        head = SECTION.match(line)
        if head:
            in_section, item_indent, section_indent = True, None, len(head.group(1))
            lines[i] = f'{head.group(1)}{head.group(2)}:'
            continue
        if not in_section or not line.strip():
            continue
        indent = len(line) - len(line.lstrip())
        # A line that is not indented more than the heading ends the section
        if indent <= section_indent:
            in_section = False
            continue
        item_indent = indent if item_indent is None else item_indent
        item = ITEM.match(line)
        # Only an item whose next line is indented more: there the text after the colon is the type
        following = lines[i + 1] if i + 1 < len(lines) else ''
        if indent == item_indent and item and following.strip() and len(following) - len(following.lstrip()) > indent:
            lines[i] = f'{item.group(1)}{item.group(2).strip()} ({item.group(3)}):'
    list_returns(lines)


def setup(app):
    """
    Connect convert_docstring before napoleon (priority 500).

    Args:
        app: sphinx.application.Sphinx
            The Sphinx application.

    Returns:
        None
    """
    app.connect('autodoc-process-docstring', convert_docstring, priority=400)
