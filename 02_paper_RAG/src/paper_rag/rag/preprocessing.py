import time
from pathlib import Path
from typing import Any
import re

import requests # type: ignore
from bs4 import BeautifulSoup, Comment, Tag  # type: ignore

from ..paths import HTML_DIR, MD_DIR

MAX_CHUNK_CHARS = 4000 #

SKIP_SECTIONS = {
    "Appendix G Details of Task Phrasing and Specifications",  # GPT-3
    "Appendix F Model samples",                                # InstructGPT
    "Appendix J Evaluation Prompts and Settings",              # DeepSeek-R1
}

HEADING_LEVELS = {
    "ltx_title_document": "#",
    "ltx_title_abstract": "##",
    "ltx_title_section": "##",
    "ltx_title_appendix": "##",
    "ltx_title_subsection": "###",
    "ltx_title_subsubsection": "####",
    "ltx_title_paragraph": "#####",
}


def fetch_html(url: str) -> bytes:
    response = requests.get(
        url,
        headers={"User-Agent": "research-paper-rag (mailto:khamitsev.david@gmail.com)"},
        timeout=10,
    )
    response.raise_for_status()
    time.sleep(3)
    return response.content


def convert_to_markdown(html: bytes) -> str:
    soup = BeautifulSoup(html, "lxml")
    root = soup.select_one("article.ltx_document")
    if root is None:
        raise ValueError("Article container not found")

    def walk_tree(node: Tag) -> str:
        classes = node.get("class", [])
        if "ltx_bibliography" in classes:
            return ""
        if node.name == "math":
            latex = node.get("alttext", "")
            formula = (
                f"$${latex}$$"
                if node.get("display") == "block"
                else f"${latex}$"  # $$ — block; $ — inline
            )
            return formula

        result = ""
        for child in node.children:
            if isinstance(child, Tag):
                piece = walk_tree(child)
                if (result.endswith("$") 
                    and piece.startswith("$")):
                    result += " "
                result += piece
            elif not isinstance(child, Comment):
                result += str(child)

        for class_name in classes:
            if class_name in HEADING_LEVELS:
                title = " ".join(result.split())
                return f"\n\n\x00{HEADING_LEVELS[class_name]} {title}\n\n"

        return result

    markdown = walk_tree(root)
    markdown = re.sub(r"(?m)^(?=#{1,6} )", r"\\", markdown)
    markdown = markdown.replace("\x00", "")
    start = ("\n" + markdown).find("\n# ")
    if start != -1:
        markdown = markdown[start:]
    while "\n\n\n" in markdown:
        markdown = markdown.replace("\n\n\n", "\n\n")

    return markdown


def add_chunk(
    chunks: list[dict[str, Any]],
    text: str,
    section_path: list[str],
    article_name: str,
    url: str,
    category: str,
    year: int,
) -> None:

    if not text.strip() or SKIP_SECTIONS.intersection(section_path):
        return
    idx = len(chunks)
    chunks.append({
        "id": f"{article_name}::{idx}",
        "text": text,
        "metadata": {
            "name": article_name,
            "link": url,
            "category": category,
            "year": year,
            "chunk_idx": idx,
            "path": " -> ".join(section_path),
        },
    })


def create_chunks(
    markdown: str, article_name: str, url: str, category: str, year: int
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    section_path: list[str] = [article_name]    
    heading_stack: list[tuple[int, str]] = [(1, article_name)]
    chunk = ""

    for line in markdown.splitlines():
        if not line.strip():
            if (chunk 
                and not chunk.endswith("\n\n") 
                and len(chunk) < MAX_CHUNK_CHARS):
                chunk += "\n"
            continue
        heading_marks, separator, name = line.partition(" ")

        is_heading = (
            separator == " "
            and 1 <= len(heading_marks) <= 6
            and all(char == "#" for char in heading_marks)
        )
        if is_heading:
            add_chunk(chunks, chunk, section_path, article_name, url, category, year)
            chunk = ""
            level = len(heading_marks)
            heading_stack = [(lvl, title) for lvl, title in heading_stack if lvl < level]
            heading_stack.append((level, name.strip()))
            section_path = [title for _, title in heading_stack]
        else:
            if chunk and len(chunk) + len(line) + 1 > MAX_CHUNK_CHARS:
                add_chunk(chunks, chunk, section_path, article_name, url, category, year)
                chunk = ""

            chunk += line + "\n"

    add_chunk(chunks, chunk, section_path, article_name, url, category, year)
    return chunks


def preprocess_paper(
    article_name: str, url: str, category: str, year: int, rebuild_md: bool = False
) -> list[dict[str, Any]]:

    html_path = HTML_DIR / f"{article_name}.html"
    if html_path.exists():
        html = html_path.read_bytes()
    else:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        html = fetch_html(url)
        html_path.write_bytes(html)

    md_path = MD_DIR / f"{article_name}.md"
    if md_path.exists() and not rebuild_md:
        markdown = md_path.read_text(encoding="UTF-8")
    else:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        markdown = convert_to_markdown(html)
        md_path.write_text(markdown, encoding="UTF-8")

    return create_chunks(markdown, article_name, url, category, year)
