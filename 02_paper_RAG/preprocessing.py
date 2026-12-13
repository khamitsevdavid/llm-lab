# imports
import requests
from bs4 import BeautifulSoup
import time
from pathlib import Path

# fmt: off
papers = {
    "attention_is_all_you_need": "https://arxiv.org/html/1706.03762v7",  # Attention is all you need (2017)
    "gpt3_few_shot_learners": "https://arxiv.org/html/2005.14165v4",  # GPT-3 (2020)
    "chinchilla_scaling_laws": "https://arxiv.org/html/2203.15556v1",  # Chinchilla (2022)
    "instructgpt_rlhf": "https://arxiv.org/html/2203.02155v1",  # InstructGPT (2022)
    "rag_lewis_2020": "https://arxiv.org/html/2005.11401v4",  # RAG Lewis et al. (2020)
    "rag_survey_wu_2024": "https://arxiv.org/html/2407.13193v3",  # RAG survey, Wu et al. (2024)
    "bge_m3_embeddings": "https://arxiv.org/html/2402.03216v2",  # BGE-M3 (2024)
    "chain_of_thought": "https://arxiv.org/html/2201.11903v6",  # Chain-of-Thought (2023)
    "deepseek_r1": "https://arxiv.org/html/2501.12948v2",  # DeepSeek-R1 (2025)
    "react_agents": "https://arxiv.org/html/2210.03629v3",  # ReAct (2022)
    "building_effective_agents": "https://www.anthropic.com/research/building-effective-agents",  # Anthropic (2024)
}
# fmt: on

html_folder = Path("papers/html/")
md_folder = Path("papers/md/")


def get_html():
    html_folder.mkdir(parents=True, exist_ok=True)
    for name, url in papers.items():
        out_html = html_folder / f"{name}.html"
        if out_html.exists():
            continue
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        out_html.write_bytes(r.content)
        print(name, r.status_code)
        time.sleep(3)


def process_html(soup: BeautifulSoup, anthropic: bool) -> str:
    if anthropic:
        return anthropic_paper(soup)

    article = soup.find("article")
    for m in article.find_all("math"):
        m.replace_with(f"${m.get('alttext', '')}$")
    for c in article.find_all("cite"):
        c.decompose()
    abstract = article.find("div", class_="ltx_abstract")
    md = "## Abstract\n"
    for p in abstract.find_all("p"):
        md += p.get_text(" ", strip=True) + "\n\n"

    sections = article.find_all("section")
    for s in sections:
        if s.get("id") in ("bib", "Sx1"):
            continue
        title = s.find(["h2", "h3", "h4", "h5", "h6"], recursive=False)
        if title:
            md += "## " + title.get_text(" ", strip=True) + "\n\n"
        for p in s.find_all("div", class_="ltx_para", recursive=False):
            if not p:
                continue
            md += p.get_text(" ", strip=True) + "\n\n"
    return md


def anthropic_paper(soup):
    main = soup.find("main")
    md = "## " + main.find("h1").get_text(" ", strip=True) + "\n\n"
    started = False

    for tag in main.find_all(["h2", "h3", "h4", "p", "li", "pre"]):
        text = tag.get_text(" ", strip=True)

        if tag.name == "p" and len(text) >= 90:
            started = True
        if text == "Acknowledgments":
            break
        if not started:
            continue

        if tag.name in ("h2", "h3", "h4"):
            md += "## " + text + "\n\n"
        else:
            md += text + "\n\n"
    return md


def check():
    for f in sorted(md_folder.glob("*.md")):
        text = f.read_text(encoding="utf-8")
        print(f.name, len(text), text.count("## "))  # символы и число разделов


def main():
    get_html()

    md_folder.mkdir(parents=True, exist_ok=True)
    for doc in sorted(html_folder.glob("*.html")):
        soup = BeautifulSoup(doc.read_bytes(), "lxml")
        anthropic = doc.stem == "building_effective_agents"
        # raw HTML -> file.md
        clean_text = process_html(soup, anthropic)
        out_md = md_folder / f"{doc.stem}.md"
        out_md.write_text(clean_text, encoding="UTF-8")

    check()


if __name__ == "__main__":
    main()
