#!/usr/bin/env python
"""
Build the documentation website from the Markdown files of the repository (docs/website/README.md explains how it works).

Steps:
    1. Copy the tracked Markdown files to <output>/source with the same folders, so the links between them keep working.
       README.md becomes the home page (index.md).
    2. Point the links to other files of the repository (scripts, config files, notebooks) to GitHub.
    3. Make one page per section of docs/README.md, with the documents of its table in the menu.
    4. Run Sphinx, which also makes the function reference from the docstrings (settings: docs/website/conf.py).

Usage:
    python docs/website/build.py [--output build/website]
    Then open <output>/html/index.html in a browser.
"""
import argparse
import os
import posixpath
import re
import shutil
import subprocess
import sys

WEBSITE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(WEBSITE))
GITHUB = 'https://github.com/FlexTRKR/PyFLEXTRKR'
# The list of documents: its sections are the sections of the website
DOCUMENT_LIST = 'docs/README.md'
# Section of the document list whose documents are in the top menu themselves
TOP_SECTION = 'Start'

LINK = re.compile(r'(?<!!)(\[(?:[^\[\]]|\[[^\]]*\])*\])\(([^)\s]+)\)')
ANCHOR = re.compile(r'<a (?:id|name)="([^"]+)"></a>')


def tracked_markdown_files():
    """
    The Markdown files that are part of the repository; local notes are not in the list.

    Returns:
        files: list of strings
            Paths relative to the repository folder.
    """
    out = subprocess.run(['git', 'ls-files', '*.md'], cwd=REPO, capture_output=True, text=True, check=True).stdout.split('\n')
    return [f for f in out if f and os.path.exists(os.path.join(REPO, f))]


def convert_link(url, folder, pages):
    """
    The link of a page of the website for a link of a Markdown file.

    Args:
        url: string
            Link target as written in the file.
        folder: string
            Folder of the file, relative to the repository folder.
        pages: set of strings
            The Markdown files of the website.

    Returns:
        url: string
            The same link for a web address, an anchor or another page; the address on GitHub for any other file or folder.
    """
    if re.match(r'(https?:|mailto:|#)', url):
        return url
    path, _, anchor = url.partition('#')
    target = posixpath.normpath(posixpath.join(folder, path))
    anchor = '#' + anchor if anchor else ''
    # README.md of the repository is the home page
    if target == 'README.md':
        return posixpath.relpath('index.md', folder or '.') + anchor
    if target in pages:
        return url
    kind = 'tree' if os.path.isdir(os.path.join(REPO, target)) else 'blob'
    return f'{GITHUB}/{kind}/main/{target}{anchor}'


def convert_text(text, folder, pages):
    """
    The text of a Markdown file with its links and anchors converted; code blocks are not changed.

    Args:
        text: string
            Text of the file.
        folder: string
            Folder of the file, relative to the repository folder.
        pages: set of strings
            The Markdown files of the website.

    Returns:
        text: string
    """
    lines, in_code = [], False
    # Loop over the lines and leave out the fenced code blocks
    for line in text.splitlines():
        if line.lstrip().startswith('```'):
            in_code = not in_code
        elif not in_code:
            line = LINK.sub(lambda m: f'{m.group(1)}({convert_link(m.group(2), folder, pages)})', line)
            # An HTML anchor is not a link target for Sphinx, a span with an id is
            line = ANCHOR.sub(r'[]{#\1}', line)
        lines.append(line)
    # A horizontal line right after a heading is an error for Sphinx, and the headings of the website do not need it
    return re.sub(r'^(#+ .*\n)\s*-{3,}[ \t]*\n', r'\1\n', '\n'.join(lines) + '\n', flags=re.M)


def toctree(entries, options=()):
    """
    A Sphinx table of contents.

    Args:
        entries: list of strings
            Pages, relative to the page with the table.
        options: list of strings (default: none)
            Options of the directive, e.g. ':hidden:'.

    Returns:
        text: string
    """
    return '\n'.join(['', '```{toctree}', *options, '', *entries, '```', ''])


def write(path, text):
    """
    Write a text file and make its folder.

    Args:
        path: string
            File to write.
        text: string
            Content of the file.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def make_source(source):
    """
    Make the source folder of Sphinx.

    Args:
        source: string
            Folder to write; it is made again if it exists.

    Returns:
        None
    """
    shutil.rmtree(source, ignore_errors=True)
    pages = set(tracked_markdown_files())

    # ---- The Markdown files ----
    texts = {}
    for name in sorted(pages):
        with open(os.path.join(REPO, name), encoding='utf-8') as f:
            texts[name] = convert_text(f.read(), posixpath.dirname(name), pages)

    # ---- One page per section of the document list: its table, and its documents in the menu ----
    menu, listed = [], set()
    folder = posixpath.dirname(DOCUMENT_LIST)
    for section in re.split(r'^## ', texts[DOCUMENT_LIST], flags=re.M)[1:]:
        title, _, body = section.partition('\n')
        # The pages that the table links to, in the order of the table; a page is only in one menu
        documents = []
        for m in LINK.finditer(body):
            target = posixpath.normpath(posixpath.join(folder, m.group(2).split('#')[0]))
            if target in pages and target not in listed:
                # The text of the link is the name in the menu
                documents.append((m.group(1)[1:-1], target))
                listed.add(target)
        if title.strip() == TOP_SECTION:
            menu += [f'{text} <{target}>' for text, target in documents]
            continue
        name = 'docs/section-' + re.sub(r'[^a-z0-9]+', '-', title.lower()).strip('-')
        write(os.path.join(source, name + '.md'),
              f'# {title}\n{body}' + toctree([f'{text} <{posixpath.relpath(d, folder)}>' for text, d in documents], [':hidden:']))
        menu.append(name)

    # ---- Write the files; the home page gets the top menu, pages in no menu are marked as such ----
    for name, text in texts.items():
        if name == 'README.md':
            write(os.path.join(source, 'index.md'), text + toctree(menu + ['Function reference <api/pyflextrkr/index>'], [':hidden:']))
        else:
            if name not in listed:
                text = '---\norphan: true\n---\n\n' + text
            write(os.path.join(source, name), text)


def main(argv=None):
    """
    Make the source folder and run Sphinx.

    Args:
        argv: list of strings (default: None = sys.argv[1:])
            Command-line arguments.

    Returns:
        code: int
            0 if the website was built and every link between its pages works.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', default=os.path.join(REPO, 'build', 'website'), help='output folder (default: build/website)')
    args = ap.parse_args(argv)
    source, html = os.path.join(args.output, 'source'), os.path.join(args.output, 'html')
    warnings_file = os.path.join(args.output, 'warnings.txt')

    make_source(source)
    shutil.rmtree(html, ignore_errors=True)
    code = subprocess.run([sys.executable, '-m', 'sphinx', '-b', 'html', '-c', WEBSITE, '-w', warnings_file, '-j', 'auto', '-q',
                           '-d', os.path.join(args.output, 'doctrees'), source, html]).returncode
    if code != 0:
        return code

    # A link to a page or heading that does not exist is an error; other warnings are only listed
    with open(warnings_file, encoding='utf-8') as f:
        broken = [line for line in f if 'xref_missing' in line or 'toc.not_readable' in line]
    if broken:
        print(f'{len(broken)} broken links:\n' + ''.join(broken))
        return 1
    print(f'Website: {os.path.join(html, "index.html")}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
