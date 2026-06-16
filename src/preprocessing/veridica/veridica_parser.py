# veridica_parser.py - Parser pentru Veridica.ro
#
# Veridica.ro este un site de monitorizare a dezinformarii (nu un fact-checker
# cu verdicte). Articolele sunt clasificate dupa sectiunea URL, nu dupa
# un verdict de tipul ADEVARAT/FALS.
#
# Structura HTML:
#   - Titlu:    <h1 class="responsiveTitle">
#   - Data:     <time>  (primul element time de pe pagina)
#   - Autor:    JSON-LD NewsArticle -> author[0].name
#   - Continut: JSON-LD articleBody  (text curat)
#               sau  div.page-content (fallback, cu posibil prefix imagine)
#   - Label:    derivat din path-ul URL (sectiunea articolului)
#
# Regula de calitate: articol valid doar daca are title + full_text + publish_date

import re
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Optional

from bs4 import BeautifulSoup


# Mapare sectiune URL -> label
URL_SECTION_LABELS = [
    ("/monitor-fake-news/",                 "DEZINFORMARE", "Monitor Fake News"),
    ("/fake-news-dezinformare-propaganda/", "DEZINFORMARE", "Dezinformare & Propagandă"),
    ("/teoria-conspiratiei/",               "DEZINFORMARE", "Teoria Conspirației"),
    ("/presa-rusa-pro-kremlin/",            "DEZINFORMARE", "Presă Pro-Kremlin"),
    ("/russkii-mir/",                       "DEZINFORMARE", "Russkii Mir"),
    ("/investigatie/",                      "INVESTIGATIE", "Investigație"),
    ("/campanii-electorale/",               "DEZINFORMARE", "Campanii Electorale"),
    ("/2024-anul-marii-resetari/",          "DEZINFORMARE", "Dezinformare & Propagandă"),
]

# Sectiuni care NU sunt relevante pentru dataset (ignorat la sitemap_manager)
IRRELEVANT_SECTIONS = [
    "/stiri/", "/opinii/", "/interviuri/", "/interviuri-video/",
    "/reportaje-video/", "/podcasturi/", "/jurnalul-lui-tetelu/",
    "/presa-rusa-independenta/", "/diverse/",
]


def label_from_url(url: str):
    """Returneaza (label, domain) pe baza sectiunii URL-ului."""
    for section, label, domain in URL_SECTION_LABELS:
        if section in url:
            return label, domain
    return "UNKNOWN", ""


class VeridicaHTMLParser:

    # ENTRY POINT

    def parse_article(self, html: str, url: str) -> Dict:
        soup    = BeautifulSoup(html, "lxml")
        jsonld  = self._extract_jsonld(soup)
        og      = self._extract_og_meta(soup)
        label, domain = label_from_url(url)

        data: Dict = {
            "url":                  url,
            "source":               "veridica.ro",
            "extraction_timestamp": datetime.now().isoformat(),
            "extraction_success":   False,
            "processing_errors":    [],
        }

        try:
            data["label"]        = label
            data["domain"]       = domain
            data["title"]        = self._extract_title(soup, jsonld, og)
            data["author"]       = self._extract_author(jsonld)
            data["publish_date"] = self._extract_date(soup, jsonld, og)
            data["tags"]         = self._extract_tags(soup)

            data["full_text"]        = self._extract_content(soup, jsonld)
            data["full_text_length"] = len(data["full_text"])

            data["image_count"]          = len(soup.find_all("img"))
            data["external_links_count"] = len(self._extract_external_links(soup))
            _, data["quote_count"]       = self._extract_quotes(data["full_text"])
            data["content_hash"]         = (
                hashlib.md5(data["full_text"][:1000].encode("utf-8")).hexdigest()
                if data["full_text"] else ""
            )

            data["og_title"]       = og.get("og:title", "")
            data["og_description"] = og.get("og:description", "")
            data["description"]    = og.get("description", "") or og.get("og:description", "")
            data["canonical_url"]  = og.get("canonical", "")

            # Regula de calitate
            missing = []
            if not data["title"].strip():
                missing.append("title")
            if data["full_text_length"] < 200:
                missing.append("full_text")
            if not data["publish_date"].strip():
                missing.append("publish_date")

            if missing:
                data["processing_errors"].append(f"Câmpuri lipsă: {', '.join(missing)}")
            else:
                data["extraction_success"] = True

        except Exception as e:
            data["processing_errors"].append(str(e))

        return data

    # JSON-LD

    def _extract_jsonld(self, soup) -> Dict:
        """Extrage primul nod NewsArticle din JSON-LD."""
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                raw = json.loads(script.string)
                nodes = raw if isinstance(raw, list) else [raw]
                for node in nodes:
                    if isinstance(node, dict) and node.get("@type") == "NewsArticle":
                        return node
            except Exception:
                pass
        return {}

    # OG / META

    def _extract_og_meta(self, soup) -> Dict:
        og: Dict[str, str] = {}
        for meta in soup.find_all("meta"):
            prop    = meta.get("property") or meta.get("name", "")
            content = meta.get("content", "")
            if prop and content:
                og[prop] = content
        link = soup.find("link", rel="canonical")
        if link:
            og["canonical"] = link.get("href", "")
        return og

    # TITLU

    def _extract_title(self, soup, jsonld: Dict, og: Dict) -> str:
        # 1. H1 cu clasa responsiveTitle
        h1 = soup.find("h1", class_="responsiveTitle")
        if h1:
            return h1.get_text(strip=True)

        # 2. Orice H1
        h1 = soup.find("h1")
        if h1:
            return h1.get_text(strip=True)

        # 3. JSON-LD headline
        if jsonld.get("headline"):
            return jsonld["headline"].strip()

        # 4. og:title fara sufixul site-ului
        og_title = og.get("og:title", "")
        if og_title:
            return re.sub(r"\s*[-|]\s*Veridica.*$", "", og_title).strip()

        return ""

    # AUTOR

    def _extract_author(self, jsonld: Dict) -> str:
        authors = jsonld.get("author", [])
        if isinstance(authors, dict):
            return authors.get("name", "")
        if isinstance(authors, list) and authors:
            first = authors[0]
            if isinstance(first, dict):
                return first.get("name", "")
        return ""

    # DATA

    def _extract_date(self, soup, jsonld: Dict, og: Dict) -> str:
        # 1. Elementul <time> de pe pagina (afisat vizibil)
        time_el = soup.find("time")
        if time_el:
            # Prefera atributul datetime daca exista
            dt = time_el.get("datetime", "")
            if dt:
                return dt
            text = time_el.get_text(strip=True)
            if text:
                return text

        # 2. JSON-LD datePublished
        if jsonld.get("datePublished"):
            return jsonld["datePublished"]

        # 3. OG / meta
        for key in ("article:published_time", "article:modified_time"):
            if og.get(key):
                return og[key]

        return ""

    # CONTINUT

    def _extract_content(self, soup, jsonld: Dict) -> str:
        # 1. JSON-LD articleBody (cel mai curat - fara caption imagine)
        body = jsonld.get("articleBody", "")
        if body and len(body) > 200:
            return body.strip()

        # 2. div.page-content (fallback HTML)
        node = soup.find("div", class_="page-content")
        if node:
            # Elimina primul element daca e copyright imagine (©)
            children = list(node.children)
            texts = []
            for child in children:
                if hasattr(child, "get_text"):
                    t = child.get_text(strip=True)
                    if t and not t.startswith("©"):
                        texts.append(t)
            content = " ".join(texts).strip()
            if len(content) > 200:
                return content

        # 3. Fallback: toate paragrafele
        return "\n".join(
            p.get_text(strip=True)
            for p in soup.find_all("p")
            if p.get_text(strip=True)
        )

    # TAGURI

    def _extract_tags(self, soup) -> List[str]:
        tags: set = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if any(p in href for p in ("/tag/", "/eticheta/", "/topic/")):
                text = a.get_text(strip=True)
                if text and len(text) < 60:
                    tags.add(text)
        return list(tags)

    # LINKURI EXTERNE

    def _extract_external_links(self, soup) -> List[str]:
        return [
            a["href"]
            for a in soup.find_all("a", href=True)
            if a["href"].startswith("http") and "veridica.ro" not in a["href"]
        ]

    # CITATE

    def _extract_quotes(self, text: str):
        quotes = re.findall(r'„([^"]{20,})"', text)
        return quotes, len(quotes)
