import requests
from requests.exceptions import RequestException, Timeout, ConnectionError
import time


def get_html(url, timeout=10, headers=None, retries=3, delay=1):
    """
    Obtine codul HTML al unei pagini web.

    Args:
        url (str): URL-ul paginii web
        timeout (int): Timeout in secunde (default: 10)
        headers (dict): Headers personalizate (optional)
        retries (int): Numarul de incercari in caz de esec (default: 3)
        delay (int): Intarzierea intre incercari in secunde (default: 1)

    Returns:
        str: Codul HTML al paginii sau None in caz de eroare
    """

    # Headers default pentru a simula un browser real
    default_headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
    }

    # Combina headers default cu cele personalizate
    if headers:
        default_headers.update(headers)

    # Asigura-te ca URL-ul incepe cu http:// sau https://
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url

    for attempt in range(retries):
        try:
            print(f"Încercarea {attempt + 1} pentru {url}")

            response = requests.get(
                url,
                headers=default_headers,
                timeout=timeout,
                allow_redirects=True
            )

            # Verifica daca cererea a fost cu succes
            response.raise_for_status()

            # Seteaza encoding-ul corect
            if response.encoding is None:
                response.encoding = 'utf-8'

            print(f"HTML obținut cu succes de la {url}")
            print(f"Status code: {response.status_code}")
            print(f"Content length: {len(response.text)} caractere")

            return response.text

        except Timeout:
            print(f"Timeout pentru {url} (încercarea {attempt + 1})")

        except ConnectionError:
            print(f"Eroare de conexiune pentru {url} (încercarea {attempt + 1})")

        except requests.exceptions.HTTPError as e:
            print(f"Eroare HTTP pentru {url}: {e} (încercarea {attempt + 1})")

        except RequestException as e:
            print(f"Eroare de cerere pentru {url}: {e} (încercarea {attempt + 1})")

        except Exception as e:
            print(f"Eroare neașteptată pentru {url}: {e} (încercarea {attempt + 1})")

        # Pauza intre incercari (exceptand ultima)
        if attempt < retries - 1:
            print(f"Aștept {delay} secunde înainte de următoarea încercare...")
            time.sleep(delay)

    print(f"Nu s-a putut obține HTML-ul după {retries} încercări")
    return None


def save_html_on_dir(url, filename=None):
    """
    Obtine HTML-ul unei pagini si il salveaza intr-un fisier.

    Args:
        url (str): URL-ul paginii web
        filename (str): Numele fisierului (optional, se genereaza automat)

    Returns:
        str: Calea catre fisierul salvat sau None in caz de eroare
    """
    html = get_html(url)

    if html is None:
        return None

    # Genereaza numele fisierului daca nu este specificat
    if filename is None:
        import re
        from urllib.parse import urlparse

        parsed_url = urlparse(url)
        domain = parsed_url.netloc.replace('www.', '')
        safe_domain = re.sub(r'[^\w\-_.]', '_', domain)
        filename = f"{safe_domain}.html"

    try:
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(html)

        print(f"HTML salvat în {filename}")
        return filename

    except Exception as e:
        print(f"Eroare la salvarea fișierului: {e}")
        return None


# Exemple de utilizare
if __name__ == "__main__":
    # Exemplu 1: Obtinerea HTML-ului
    url = "https://www.factual.ro/continut-partial-fals-foc-in-lanurile-de-cereale-pus-de-maini-criminale/"
    html_content = get_html(url)

    # if html_content:
    #     print("\nPrimele 200 de caractere din HTML:")
    #     print(html_content[:200] + "...")

    # Exemplu 2: Salvarea intr-un fisier
    print("\n" + "=" * 50)
    save_html_on_dir("https://www.factual.ro/continut-partial-fals-foc-in-lanurile-de-cereale-pus-de-maini-criminale/",
                      "../test_page.html")
