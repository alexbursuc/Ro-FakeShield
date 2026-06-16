# factual_parser.py - Parser universal pentru Factual.ro
#
# Factual.ro foloseste 4 template-uri diferite, detectate dupa clasa <body>:
#
#   1. single-declaratii      -> /declaratii/ - articole cu 5 sectiuni H2
#   2. single-dezinformari-rs -> /dezinformari-rs/ - articole blog cu template custom
#   3. page / generic         -> /continut-* - articole WordPress clasice
#   4. single-declaratii-highlight -> stub-uri fara continut (SKIP)
#
# Regula de calitate: un articol este valid DOAR daca are:
#   - title (non-gol)
#   - full_text (> 200 caractere)
#   - publish_date (non-gol)

import re
import json
import hashlib
from datetime import datetime
from typing import Dict, List, Tuple

from bs4 import BeautifulSoup


# Mapare prefixe slug -> etichete normalizate
VERDICT_SLUG_PREFIXES = [
    (["adevarat"], "ADEVĂRAT"),
    (["partial-adevarat"], "PARȚIAL ADEVĂRAT"),
    (["continut-partial-fals", "partial-fals"], "PARȚIAL FALS"),
    (["fals", "continut-fals"], "FALS"),
    (["trunchiat", "continut-trunchiat"], "TRUNCHIAT"),
    (["imposibil-de-verificat", "continut-imposibil"], "IMPOSIBIL DE VERIFICAT"),
    (["continut-inselator"], "CONȚINUT ÎNȘELĂTOR"),
    (["continut-partial"], "CONȚINUT PARȚIAL"),
    (["continut-"], "CONȚINUT PROBLEMATIC"),
]

# Mapare titlu/H1 prefix -> etichete (pentru titluri de tip "FALS | ...")
VERDICT_H1_MAP = {
    "ADEVĂRAT": "ADEVĂRAT",
    "ADEVARAT": "ADEVĂRAT",
    "FALS": "FALS",
    "PARȚIAL ADEVĂRAT": "PARȚIAL ADEVĂRAT",
    "PARTIAL ADEVARAT": "PARȚIAL ADEVĂRAT",
    "PARȚIAL FALS": "PARȚIAL FALS",
    "PARTIAL FALS": "PARȚIAL FALS",
    "TRUNCHIAT": "TRUNCHIAT",
    "IMPOSIBIL DE VERIFICAT": "IMPOSIBIL DE VERIFICAT",
    "CONȚINUT ÎNȘELĂTOR": "CONȚINUT ÎNȘELĂTOR",
    "CONTINUT INSELATOR": "CONȚINUT ÎNȘELĂTOR",
    "CONȚINUT PARȚIAL FALS": "CONȚINUT PARȚIAL FALS",
    "CONȚINUT FALS": "CONȚINUT FALS",
}

# Mapare URL path -> domeniu
URL_DOMAIN_MAP = [
    ("/politica/",            "Politică"),
    ("/justitie/",            "Justiție"),
    ("/finante/",             "Finanțe"),
    ("/economie/",            "Economie"),
    ("/energie/",             "Energie"),
    ("/externe/",             "Externe"),
    ("/alegeri",              "Alegeri"),
    ("/razboi-in-ucraina/",   "Ucraina"),
    ("/dezinformari",         "Dezinformări"),
    ("/electoral",            "Electoral"),
    ("/declaratii-highlight/","Declarații"),
    ("/declaratii/",          "Declarații"),
]

# Sectiunile din template-ul declaratii
SECTION_HEADINGS = {
    "declarația": "declaratia",
    "declaratia": "declaratia",
    "context": "context",
    "ce verificăm": "ce_verificam",
    "ce verificam": "ce_verificam",
    "verificare": "verificare",
    "concluzie": "concluzie",
    "concluzii": "concluzie",
}

# Text de navigare - ignorat la extragere continut
NAV_TEXTS = {"TOATE VERIFICĂRILE", "TOȚI POLITICIENII", "Susține-ne", "Acasă", "Vezi mai mult"}


class FactualHTMLParser:

    # ENTRY POINT

    def parse_article(self, html: str, url: str) -> Dict:
        soup = BeautifulSoup(html, "lxml")

        template   = self._detect_template(soup)
        jsonld     = self._extract_jsonld(soup)
        og         = self._extract_og_meta(soup)

        data: Dict = {
            "url":                  url,
            "extraction_timestamp": datetime.now().isoformat(),
            "article_format":       template,
            "extraction_success":   False,
            "processing_errors":    [],
        }

        # Stub-uri fara continut - skip
        if template == "declaratii-highlight":
            data["processing_errors"].append("Template declaratii-highlight - fără conținut")
            return data

        try:
            data["label"]        = self._extract_verdict(soup, url, jsonld)
            data["title"]        = self._extract_title(soup, og)
            data["author"]       = self._extract_author(soup, template, jsonld)
            data["publish_date"] = self._extract_publish_date(soup, template, jsonld, og)
            data["source"]       = self._extract_source(soup, template, jsonld)
            data["domain"]       = self._extract_domain(url, jsonld)
            data["tags"]         = self._extract_tags(soup)

            sections             = self._extract_sections(soup, template)
            data["claim"]        = sections.get("declaratia", "")
            data["context"]      = sections.get("context", "")
            data["what_we_check"]= sections.get("ce_verificam", "")
            data["fact"]         = sections.get("verificare", "")
            data["conclusion"]   = sections.get("concluzie", "")

            data["full_text"]    = self._get_full_text(soup, template, sections)
            data["full_text_length"] = len(data["full_text"])

            data["image_count"], data["video_count"] = self._extract_media_counts(soup)
            data["external_links_count"] = len(self._extract_external_links(soup))
            _, data["quote_count"] = self._extract_quotes(data["full_text"])
            data["content_hash"] = hashlib.md5(
                data["full_text"][:1000].encode("utf-8")
            ).hexdigest() if data["full_text"] else ""

            # OG extras
            data["og_title"]       = og.get("og:title", "")
            data["og_description"] = og.get("og:description", "")
            data["og_image"]       = og.get("og:image", "")
            data["canonical_url"]  = og.get("canonical", "")
            data["description"]    = og.get("description", "") or og.get("og:description", "")

            # Regula de calitate: titlu + continut + data obligatorii
            missing = []
            if not data["title"].strip():
                missing.append("title")
            if data["full_text_length"] < 200:
                missing.append("full_text")
            if not data["publish_date"].strip():
                missing.append("publish_date")

            if missing:
                data["processing_errors"].append(
                    f"Câmpuri lipsă: {', '.join(missing)}"
                )
            else:
                data["extraction_success"] = True

        except Exception as e:
            data["processing_errors"].append(str(e))

        return data

    # DETECTARE TEMPLATE

    def _detect_template(self, soup) -> str:
        body = soup.body
        if not body:
            return "unknown"
        classes = " ".join(body.get("class", []))

        if "single-declaratii-highlight" in classes:
            return "declaratii-highlight"
        if "single-declaratii" in classes:
            return "declaratii"
        if "single-dezinformari-rs" in classes or "single-dezinformari" in classes:
            return "dezinformari-rs"

        # Blog-post (WordPress page sau post clasic)
        if soup.find(class_="entry-content"):
            return "blog-post"

        # Fallback pe baza structurii HTML
        if soup.find("span", class_="ultp-post-date__val"):
            return "dezinformari-rs"
        return "blog-post"

    # JSON-LD

    def _extract_jsonld(self, soup) -> Dict:
        result = {"webpage": {}, "claimreview": {}, "breadcrumb": {}}
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                raw = json.loads(script.string)
                candidates: List[Dict] = []
                if isinstance(raw, list):
                    for item in raw:
                        if isinstance(item, dict):
                            candidates.extend(item.get("@graph", [item]))
                elif isinstance(raw, dict):
                    candidates.extend(raw.get("@graph", [raw]))

                for node in candidates:
                    if not isinstance(node, dict):
                        continue
                    t = node.get("@type", "")
                    if t == "ClaimReview" and not result["claimreview"]:
                        result["claimreview"] = node
                    elif t in ("WebPage", "Article", "NewsArticle") and not result["webpage"]:
                        result["webpage"] = node
                    elif t == "BreadcrumbList" and not result["breadcrumb"]:
                        result["breadcrumb"] = node
            except Exception:
                pass
        return result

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

    # VERDICT

    def _extract_verdict(self, soup, url: str, jsonld: Dict) -> str:
        # 0. Barometru card image - prezent pe TOATE articolele vechi si noi
        #    <img class="barometru-card" alt="Fals">
        img = soup.find("img", class_="barometru-card")
        if img:
            alt = img.get("alt", "").strip()
            if alt:
                return self._normalize_verdict(alt)

        # 1. ClaimReview JSON-LD (articole noi)
        cr = jsonld.get("claimreview", {})
        if cr:
            alt = cr.get("reviewRating", {}).get("alternateName", "")
            if alt:
                return alt.strip()

        # 2. H1 cu prefix "VERDICT | Titlu" sau "VERDICT: Titlu"
        h1 = soup.find("h1")
        if h1:
            text = h1.get_text(strip=True)
            verdict = self._verdict_from_h1(text)
            if verdict:
                return verdict

        # 3. URL slug
        return self._verdict_from_url(url)

    def _normalize_verdict(self, text: str) -> str:
        """Normalizeaza textul alt al imaginii barometru la eticheta standard."""
        mapping = {
            "adevărat":               "ADEVĂRAT",
            "adevarat":               "ADEVĂRAT",
            "fals":                   "FALS",
            "parțial adevărat":       "PARȚIAL ADEVĂRAT",
            "partial adevarat":       "PARȚIAL ADEVĂRAT",
            "parțial fals":           "PARȚIAL FALS",
            "partial fals":           "PARȚIAL FALS",
            "trunchiat":              "TRUNCHIAT",
            "imposibil de verificat": "IMPOSIBIL DE VERIFICAT",
            "conținut înșelător":     "CONȚINUT ÎNȘELĂTOR",
            "continut inselator":     "CONȚINUT ÎNȘELĂTOR",
            "lipsă context":          "LIPSĂ CONTEXT",
            "lipsa context":          "LIPSĂ CONTEXT",
        }
        return mapping.get(text.lower(), text.upper())

    def _verdict_from_h1(self, text: str) -> str:
        """Extrage verdictul dintr-un titlu de tip 'VERDICT | Titlu'."""
        for sep in (" | ", ": ", " I "):
            if sep in text:
                prefix = text.split(sep)[0].strip().upper()
                # Normalizare diacritice
                prefix = prefix.replace("Ă", "Ă").replace("Â", "Â")
                for key, label in VERDICT_H1_MAP.items():
                    if key.upper() == prefix:
                        return label
                # Potrivire partiala pentru robustete
                for key, label in VERDICT_H1_MAP.items():
                    if key.upper() in prefix or prefix in key.upper():
                        return label
        return ""

    def _verdict_from_url(self, url: str) -> str:
        """Extrage verdictul din slug-ul URL-ului."""
        segments = url.lower().rstrip("/").split("/")
        for seg in reversed(segments):   # ultimul segment primul
            for prefixes, label in VERDICT_SLUG_PREFIXES:
                for prefix in prefixes:
                    if seg.startswith(prefix):
                        return label
        return "UNKNOWN"

    # TITLU

    def _extract_title(self, soup, og: Dict) -> str:
        h1 = soup.find("h1")
        if h1:
            text = h1.get_text(strip=True)
            # Elimina prefixul verdict: "ADEVARAT | Titlu real"
            for sep in (" | ", " I "):
                if sep in text:
                    parts = text.split(sep, 1)
                    if len(parts) == 2:
                        return parts[1].strip()
            # Elimina prefix cu doua puncte: "CONTINUT PARTIAL FALS: Titlu real"
            m = re.match(
                r'^(ADEV[ĂA]RAT|FALS|PAR[ȚT]IAL|TRUN[CK]HIAT|IMPOSIBIL|CON[ȚT]INUT)[^:]*:\s*(.+)$',
                text, re.IGNORECASE
            )
            if m:
                return m.group(2).strip()
            return text

        # Fallback: og:title fara sufixul site-ului
        og_title = og.get("og:title", "")
        if og_title:
            return re.sub(r'\s*[-|]\s*Factual.*$', '', og_title).strip()

        tag = soup.find("title")
        if tag:
            return re.sub(r'\s*[-|]\s*Factual.*$', '', tag.get_text(strip=True)).strip()

        return ""

    # AUTOR (persoana care a facut afirmatia)

    def _extract_author(self, soup, template: str, jsonld: Dict) -> str:
        # 1. ClaimReview JSON-LD -> itemReviewed.author.name
        cr = jsonld.get("claimreview", {})
        if cr:
            item   = cr.get("itemReviewed", {})
            author = item.get("author", {})
            if isinstance(author, dict) and author.get("name"):
                return author["name"]

        # 2. Template declaratii: <p class="has-stringer-font-family">
        if template == "declaratii":
            content = self._get_article_content_node(soup)
            if content:
                p = content.find("p", class_="has-stringer-font-family")
                if p:
                    name = p.get_text(strip=True)
                    if name and len(name) < 80:
                        return name

        # 3. Link la /persoane/
        content = self._get_article_content_node(soup) or soup.body
        if content:
            for a in content.find_all("a", href=True):
                if "/persoane/" in a["href"]:
                    name = a.get_text(strip=True)
                    if name and len(name) < 80:
                        return name

        return ""

    # DATA PUBLICARII

    def _extract_publish_date(self, soup, template: str, jsonld: Dict, og: Dict) -> str:
        # 1. Template declaratii / dezinformari-rs: span.ultp-post-date__val
        if template in ("declaratii", "dezinformari-rs"):
            span = soup.find("span", class_="ultp-post-date__val")
            if span:
                return span.get_text(strip=True)

        # 2. ClaimReview JSON-LD
        cr = jsonld.get("claimreview", {})
        if cr and cr.get("datePublished"):
            return cr["datePublished"]

        # 3. WebPage JSON-LD
        wp = jsonld.get("webpage", {})
        if wp and wp.get("datePublished"):
            return wp["datePublished"]

        # 4. og: meta
        for key in ("article:published_time", "article:modified_time"):
            if og.get(key):
                return og[key]

        return ""

    # SURSA AFIRMATIEI

    def _extract_source(self, soup, template: str, jsonld: Dict) -> str:
        # 1. ClaimReview JSON-LD -> firstAppearance.url
        cr = jsonld.get("claimreview", {})
        if cr:
            item = cr.get("itemReviewed", {})
            fa   = item.get("firstAppearance", {})
            if isinstance(fa, dict) and fa.get("url"):
                return fa["url"]

        # 2. Template declaratii: paragraf "Sursa afirmatiei:..."
        if template == "declaratii":
            node = self._get_article_content_node(soup)
            if node:
                for p in node.find_all("p"):
                    t = p.get_text(strip=True)
                    if t.startswith("Sursa afirmației:"):
                        return t.replace("Sursa afirmației:", "").strip()

        return ""

    # DOMENIU

    def _extract_domain(self, url: str, jsonld: Dict) -> str:
        # 1. URL path
        for path, domain in URL_DOMAIN_MAP:
            if path in url:
                return domain

        # 2. Breadcrumb JSON-LD (doar categorii cu URL propriu)
        bc    = jsonld.get("breadcrumb", {})
        items = bc.get("itemListElement", [])
        for item in items[1:]:
            if isinstance(item, dict) and item.get("item") and item.get("name"):
                name = item["name"]
                if name not in ("Acasă",):
                    return name

        # 3. Infera din slug
        slug = url.lower().rstrip("/").split("/")[-1]
        if slug.startswith("continut"):
            return "Dezinformări"

        return ""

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

    # NOD CONTINUT ARTICOL

    def _get_article_content_node(self, soup):
        """Returneaza nodul HTML principal al articolului (nu navigare/footer)."""
        # Gaseste ultp-wrapper-block care contine blocuri de heading de articol
        for wrapper in soup.find_all(class_="ultp-wrapper-block"):
            if wrapper.find("div", class_="wp-block-ultimate-post-heading"):
                return wrapper
        # Dezinformari-rs: continut in wp-block-ultimate-post-post-content
        pc = soup.find(class_="wp-block-ultimate-post-post-content")
        if pc:
            return pc
        # Blog-post
        entry = soup.find(class_="entry-content")
        if entry:
            return entry
        return soup.body

    # SECTIUNI H2 (numai pentru template declaratii)

    def _extract_sections(self, soup, template: str) -> Dict[str, str]:
        sections: Dict[str, str] = {}
        if template != "declaratii":
            return sections

        content = self._get_article_content_node(soup)
        if not content:
            return sections

        heading_blocks = content.find_all("div", class_="wp-block-ultimate-post-heading")
        for block in heading_blocks:
            h2 = block.find("h2")
            if not h2:
                continue
            heading_text = h2.get_text(strip=True).lower()
            section_key  = None
            for pattern, key in SECTION_HEADINGS.items():
                if pattern in heading_text:
                    section_key = key
                    break
            if not section_key:
                continue

            # Colecteaza toti fratii pana la urmatorul heading block
            texts: List[str] = []
            sib = block.find_next_sibling()
            while sib:
                if sib.name and "wp-block-ultimate-post-heading" in " ".join(sib.get("class", [])):
                    break
                t = sib.get_text(separator=" ", strip=True)
                if t and not self._is_nav_text(t):
                    texts.append(t)
                sib = sib.find_next_sibling()

            sections[section_key] = " ".join(texts).strip()

        return sections

    def _is_nav_text(self, text: str) -> bool:
        return any(nav in text for nav in NAV_TEXTS) and len(text) < 120

    # TEXT COMPLET

    def _get_full_text(self, soup, template: str, sections: Dict) -> str:
        # Template declaratii: combina sectiunile in ordine logica
        if template == "declaratii" and sections:
            parts = []
            for key in ("declaratia", "context", "ce_verificam", "verificare", "concluzie"):
                val = sections.get(key, "").strip()
                if val:
                    parts.append(val)
            if parts:
                return "\n\n".join(parts)
            # Fallback: tot textul din content node (daca sectiunile sunt goale)
            node = self._get_article_content_node(soup)
            if node:
                return node.get_text(separator="\n", strip=True)

        # Template dezinformari-rs: wp-block-ultimate-post-post-content
        if template == "dezinformari-rs":
            pc = soup.find(class_="wp-block-ultimate-post-post-content")
            if pc:
                return pc.get_text(separator="\n", strip=True)
            entry = soup.find(class_="entry-content")
            if entry:
                return entry.get_text(separator="\n", strip=True)

        # Blog-post: entry-content
        entry = soup.find(class_="entry-content")
        if entry:
            return entry.get_text(separator="\n", strip=True)

        # Fallback: toate paragrafele
        return "\n".join(
            p.get_text(strip=True)
            for p in soup.find_all("p")
            if p.get_text(strip=True)
        )

    # MEDIA

    def _extract_media_counts(self, soup) -> Tuple[int, int]:
        return len(soup.find_all("img")), len(soup.find_all("iframe"))

    # LINKURI EXTERNE

    def _extract_external_links(self, soup) -> List[str]:
        return [
            a["href"]
            for a in soup.find_all("a", href=True)
            if a["href"].startswith("http") and "factual.ro" not in a["href"]
        ]

    # CITATE

    def _extract_quotes(self, text: str) -> Tuple[List[str], int]:
        quotes = re.findall(r'„([^"]{20,})"', text)
        return quotes, len(quotes)
