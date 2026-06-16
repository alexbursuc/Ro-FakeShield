import advertools as adv
import pandas as pd
import json
import hashlib
from datetime import datetime
from pathlib import Path
import requests
from urllib.parse import urljoin
import yaml
from typing import Dict, List, Union


class UniversalSitemapMonitor:
    """
    Monitor universal de sitemap-uri pentru orice site web
    Suporta configuratii multiple si monitorizare multi-site
    """

    def __init__(self, config: Union[str, Dict] = None):
        """
        Initializeaza monitorul cu configuratia specificata

        Args:
            config: Path catre fisier de configurare sau dict cu configuratia
        """
        if isinstance(config, str):
            self.config = self._load_config_file(config)
        elif isinstance(config, dict):
            self.config = config
        else:
            # Configuratie default pentru recorder.ro
            self.config = self._get_default_config()

        self.site_name = self.config['site']['name']
        self.base_url = self.config['site']['base_url']

        # Configureaza directoarele si fisierele
        self._setup_directories_and_files()

        # Incarca starea
        self.state = self._load_state()

        print(f"Monitor inițializat pentru: {self.site_name} ({self.base_url})")

    def _get_default_config(self):
        """Returneaza configuratia default pentru recorder.ro"""
        return {
            'site': {
                'name': 'Recorder',
                'base_url': 'https://recorder.ro',
                'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'timeout': 10,
                'max_workers': 4
            },
            'sitemaps': {
                'discovery_urls': [
                    '/robots.txt'
                ],
                'custom_urls': [],  # URL-uri custom de sitemap-uri
                'recursive': True,
                'exclude_patterns': []  # Pattern-uri de exclus din procesare
            },
            'files': {
                'directory': '{}',  # Director pentru fiecare site
                'state_file': '{}_state.json',
                'urls_file': '{}_all_urls.csv',
                'sitemaps_file': '{}_sitemaps.csv'
            },
            'monitoring': {
                'check_interval_hours': 24,
                'retry_attempts': 3,
                'enable_notifications': False
            }
        }

    def _load_config_file(self, config_path: str):
        """Incarca configuratia din fisier (JSON sau YAML)"""
        config_file = Path(config_path)

        if not config_file.exists():
            raise FileNotFoundError(f"Fișierul de configurare {config_path} nu există")

        with open(config_file, 'r', encoding='utf-8') as f:
            if config_path.endswith('.yaml') or config_path.endswith('.yml'):
                return yaml.safe_load(f)
            else:
                return json.load(f)

    def _format_filename(self, template: str):
        """Formateaza numele fisierului cu numele site-ului"""
        safe_name = "".join(c for c in self.site_name if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_name = safe_name.replace(' ', '_').lower()
        return template.format(safe_name)

    def _setup_directories_and_files(self):
        """Configureaza directoarele si caile catre fisiere"""
        safe_name = "".join(c for c in self.site_name if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_name = safe_name.replace(' ', '_').lower()

        # Gaseste calea catre directorul src
        current_file_dir = Path(__file__).parent.parent  # directorul src
        scrapping_dir = current_file_dir / "data"

        # Creeaza structura de directoare
        # scrapping_dir/
        #   recorder/
        #     sitemap/
        #       (cele 3 fisiere aici)

        news_sitename_dir = scrapping_dir / f"{safe_name}"
        sitemap_dir = news_sitename_dir / "sitemap"

        # Creeaza directoarele daca nu exista
        sitemap_dir.mkdir(parents=True, exist_ok=True)

        print(f"Directoare create/verificate:")
        print(f"   Recorder: {news_sitename_dir}")
        print(f"   Sitemap: {sitemap_dir}")

        # Toate fisierele se salveaza in directorul sitemap
        self.site_directory = sitemap_dir

        print(f"Director pentru fișiere: {self.site_directory}")

        # Configureaza caile catre toate cele 3 fisiere in directorul sitemap
        self.state_file = sitemap_dir / self._format_filename(self.config['files']['state_file'])
        self.urls_file = sitemap_dir / self._format_filename(self.config['files']['urls_file'])
        self.sitemaps_file = sitemap_dir / self._format_filename(self.config['files']['sitemaps_file'])

        print(f"Fișiere configurate:")
        print(f"   State: {self.state_file}")
        print(f"   URLs: {self.urls_file}")
        print(f"   Sitemaps: {self.sitemaps_file}")

    def __post_init__(self):
        """Finalizeaza initializarea dupa setarea configuratiei"""
        # Formateaza numele fisierelor
        self.state_file = Path(self._format_filename(self.config['files']['state_file']))
        self.urls_file = self._format_filename(self.config['files']['urls_file'])
        self.sitemaps_file = self._format_filename(self.config['files']['sitemaps_file'])

    def _get_csv_integrity_hash(self):
        """Calculeaza hash-ul pentru integritatea fisierului CSV"""
        csv_file = Path(self.urls_file)
        if not csv_file.exists():
            return None

        try:
            # Citeste CSV si calculeaza hash pe baza continutului
            df = pd.read_csv(csv_file, low_memory=False)
            # Sorteaza pentru a avea un hash consistent
            df_sorted = df.sort_values('loc') if 'loc' in df.columns else df
            content_str = df_sorted.to_string()
            return hashlib.md5(content_str.encode()).hexdigest()
        except Exception as e:
            print(f" Eroare la calcularea hash-ului CSV: {e}")
            return None

    def _load_state(self):
        """Incarca starea precedenta din fisier"""
        if self.state_file.exists():
            try:
                with open(self.state_file, 'r', encoding='utf-8') as f:
                    state = json.load(f)
                    # Converteste lista inapoi in set
                    if 'processed_urls' in state and isinstance(state['processed_urls'], list):
                        state['processed_urls'] = set(state['processed_urls'])
                    return state
            except Exception as e:
                print(f" Eroare la încărcarea stării: {e}")

        return {
            'site_name': self.site_name,
            'base_url': self.base_url,
            'last_check': None,
            'known_sitemaps': {},
            'processed_urls': set(),
            'total_runs': 0,
            'config_hash': self._get_config_hash(),
            'csv_integrity_hash': None
        }

    def _get_config_hash(self):
        """Calculeaza hash-ul configuratiei pentru a detecta modificarile"""
        config_str = json.dumps(self.config, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()

    def _save_state(self):
        """Salveaza starea curenta in fisier"""
        # Pregateste starea pentru salvare
        state_to_save = self.state.copy()
        state_to_save['processed_urls'] = list(self.state['processed_urls'])
        state_to_save['config_hash'] = self._get_config_hash()

        with open(self.state_file, 'w', encoding='utf-8') as f:
            json.dump(state_to_save, f, indent=2, ensure_ascii=False)

    def _get_sitemap_hash(self, sitemap_url: str):
        """Calculeaza hash-ul unui sitemap pentru a detecta modificarile"""
        try:
            headers = {
                'User-Agent': self.config['site']['user_agent']
            }

            response = requests.get(
                sitemap_url,
                headers=headers,
                timeout=self.config['site']['timeout']
            )
            response.raise_for_status()

            return {
                'hash': hashlib.md5(response.content).hexdigest(),
                'size': len(response.content),
                'last_modified': response.headers.get('Last-Modified', ''),
                'status': response.status_code,
                'content_type': response.headers.get('Content-Type', '')
            }

        except Exception as e:
            print(f" Eroare la calcularea hash-ului pentru {sitemap_url}: {e}")
            return None

    def discover_sitemaps(self):
        """Descopera toate sitemap-urile disponibile pentru site"""
        discovered_sitemaps = []

        # URL-uri de discovery
        discovery_urls = []
        for path in self.config['sitemaps']['discovery_urls']:
            if path.startswith('http'):
                discovery_urls.append(path)
            else:
                discovery_urls.append(urljoin(self.base_url, path))

        # Adauga URL-uri custom
        discovery_urls.extend(self.config['sitemaps']['custom_urls'])

        print(f"Căutând sitemap-uri pentru {self.site_name}...")
        print(f"   Verificând {len(discovery_urls)} locații potențiale")

        for url in discovery_urls:
            try:
                df = adv.sitemap_to_df(
                    sitemap_url=url,
                    max_workers=2,
                    recursive=False,  # Nu proceseaza inca
                    request_headers={
                        'User-Agent': self.config['site']['user_agent']
                    }
                )

                if not df.empty:
                    # Verifica pattern-urile de excludere
                    should_exclude = False
                    for pattern in self.config['sitemaps']['exclude_patterns']:
                        if pattern in url:
                            should_exclude = True
                            print(f" Exclus (pattern '{pattern}'): {url}")
                            break

                    if not should_exclude:
                        discovered_sitemaps.append(url)
                        print(f"Găsit sitemap: {url}")

            except Exception as e:
                print(f"Nu s-a putut accesa {url}: {e}")

        print(f"Total sitemap-uri descoperite: {len(discovered_sitemaps)}")
        return discovered_sitemaps

    def check_for_changes(self):
        """Verifica care sitemap-uri sunt noi sau modificate si integritatea CSV-ului"""
        current_sitemaps = self.discover_sitemaps()
        changes = {
            'new_sitemaps': [],
            'modified_sitemaps': [],
            'unchanged_sitemaps': [],
            'removed_sitemaps': [],
            'csv_integrity_compromised': False,
            'full_refresh_needed': False
        }

        print(f"\n{'=' * 50}")
        print(f"VERIFICARE MODIFICĂRI - {self.site_name}")
        print(f"{'=' * 50}")
        print(f"Sitemap-uri actuale: {len(current_sitemaps)}")
        print(f"Sitemap-uri cunoscute: {len(self.state['known_sitemaps'])}")

        # Verifica integritatea CSV-ului
        current_csv_hash = self._get_csv_integrity_hash()
        stored_csv_hash = self.state.get('csv_integrity_hash')

        if stored_csv_hash and current_csv_hash and current_csv_hash != stored_csv_hash:
            changes['csv_integrity_compromised'] = True
            print(f" INTEGRITATE CSV COMPROMISĂ!")
            print(f"   Hash stored: {stored_csv_hash[:8]}...")
            print(f"   Hash curent: {current_csv_hash[:8]}...")
            print(f"   Se va executa o actualizare completă pentru a restaura datele")
            changes['full_refresh_needed'] = True
        elif not stored_csv_hash and current_csv_hash:
            print(f"Prima verificare de integritate CSV")

        for sitemap_url in current_sitemaps:
            current_info = self._get_sitemap_hash(sitemap_url)

            if not current_info:
                continue

            if sitemap_url not in self.state['known_sitemaps']:
                changes['new_sitemaps'].append(sitemap_url)
                print(f"SITEMAP NOU: {sitemap_url}")
            else:
                old_info = self.state['known_sitemaps'][sitemap_url]

                if (current_info['hash'] != old_info.get('hash') or
                        current_info['size'] != old_info.get('size') or
                        changes['full_refresh_needed']):

                    if not changes['full_refresh_needed']:
                        changes['modified_sitemaps'].append(sitemap_url)
                        print(f"MODIFICAT: {sitemap_url}")
                        print(f"   Schimbare dimensiune: {old_info.get('size', 0)} -> {current_info['size']}")
                    else:
                        # La refresh complet, trateaza toate ca fiind modificate
                        changes['modified_sitemaps'].append(sitemap_url)
                else:
                    changes['unchanged_sitemaps'].append(sitemap_url)
                    print(f"Neschimbat: {sitemap_url}")

        # La refresh complet, proceseaza toate sitemap-urile cunoscute
        if changes['full_refresh_needed']:
            # Adauga toate sitemap-urile cunoscute la lista de modificate
            for sitemap_url in self.state['known_sitemaps'].keys():
                if sitemap_url not in changes['modified_sitemaps']:
                    changes['modified_sitemaps'].append(sitemap_url)

        # Verifica sitemap-urile eliminate
        for old_sitemap in self.state['known_sitemaps'].keys():
            if old_sitemap not in current_sitemaps:
                changes['removed_sitemaps'].append(old_sitemap)
                print(f" ELIMINAT: {old_sitemap}")

        return changes

    def process_sitemap(self, sitemap_url: str, is_new: bool = True):
        """Proceseaza un singur sitemap"""
        try:
            action = "Procesez sitemap nou" if is_new else "Reprocesez sitemap modificat"
            print(f"\n{action}: {sitemap_url}")

            df = adv.sitemap_to_df(
                sitemap_url=sitemap_url,
                max_workers=self.config['site']['max_workers'],
                recursive=self.config['sitemaps']['recursive'],
                request_headers={
                    'User-Agent': self.config['site']['user_agent']
                }
            )

            if not df.empty:
                # Adauga metadata
                df['source_sitemap'] = sitemap_url
                df['site_name'] = self.site_name
                df['base_url'] = self.base_url
                df['discovered_at'] = datetime.now().isoformat()
                df['is_new_discovery'] = is_new

                print(f"Procesate {len(df)} URL-uri din {sitemap_url}")

                # Actualizeaza starea
                sitemap_info = self._get_sitemap_hash(sitemap_url)
                if sitemap_info:
                    sitemap_info.update({
                        'url_count': len(df),
                        'last_processed': datetime.now().isoformat()
                    })
                    self.state['known_sitemaps'][sitemap_url] = sitemap_info

                return df

        except Exception as e:
            print(f"Eroare la procesarea {sitemap_url}: {e}")

        return pd.DataFrame()

    def incremental_update(self):
        """Executa o actualizare incrementala cu pastrarea ordinii"""
        print(f"\n{'=' * 70}")
        print(f"ACTUALIZARE INCREMENTALĂ - {self.site_name}")
        print(f"   RUN #{self.state['total_runs'] + 1}")
        print(f"{'=' * 70}")

        changes = self.check_for_changes()
        to_process = changes['new_sitemaps'] + changes['modified_sitemaps']

        if not to_process:
            print(f"\nNu sunt modificări pentru {self.site_name}!")
            return None

        print(f"\nPROCESARE NECESARĂ:")
        print(f"   - Sitemap-uri noi: {len(changes['new_sitemaps'])}")
        print(f"   - Sitemap-uri modificate: {len(changes['modified_sitemaps'])}")
        print(f"   - Total de procesat: {len(to_process)}")

        # Incarca datele existente
        existing_df = pd.DataFrame()
        if self.urls_file.exists():
            try:
                existing_df = pd.read_csv(self.urls_file)
                print(f"Încărcate {len(existing_df)} URL-uri existente din {self.urls_file}")
            except Exception as e:
                print(f" Eroare la încărcarea datelor: {e}")

        # Proceseaza sitemap-urile
        new_data_frames = []
        sitemap_urls_to_remove = []  # Track sitemap-urile care trebuie eliminate

        for sitemap_url in to_process:
            is_new = sitemap_url in changes['new_sitemaps']
            df = self.process_sitemap(sitemap_url, is_new)

            if not df.empty:
                new_data_frames.append(df)

                # Pentru sitemap-uri modificate, marcheaza pentru eliminare
                # dar NU elimina inca din existing_df
                if not is_new:
                    sitemap_urls_to_remove.append(sitemap_url)

        # Combina si salveaza datele
        if new_data_frames:
            new_df = pd.concat(new_data_frames, ignore_index=True)

            if not existing_df.empty and not changes.get('full_refresh_needed', False):
                # IMBUNATATIRE: Elimina doar URL-urile din sitemap-urile modificate
                # DUPA ce am procesat toate sitemap-urile
                if sitemap_urls_to_remove:
                    existing_df = existing_df[~existing_df['source_sitemap'].isin(sitemap_urls_to_remove)]
                    print(f" Eliminate URL-uri din {len(sitemap_urls_to_remove)} sitemap-uri modificate")

                # Merge intelligent - pastreaza ordinea originala pentru URL-urile existente
                existing_urls = set(existing_df['loc']) if not existing_df.empty else set()
                truly_new_df = new_df[~new_df['loc'].isin(existing_urls)]

                if not truly_new_df.empty:
                    combined_df = pd.concat([existing_df, truly_new_df], ignore_index=True)
                    print(f"Adăugate {len(truly_new_df)} URL-uri noi")
                else:
                    # Daca nu sunt URL-uri cu adevarat noi, combina oricum pentru a actualiza metadata
                    # pentru sitemap-urile modificate
                    if sitemap_urls_to_remove:
                        # Adauga URL-urile din sitemap-urile modificate
                        updated_sitemap_df = new_df[new_df['source_sitemap'].isin(sitemap_urls_to_remove)]
                        if not updated_sitemap_df.empty:
                            combined_df = pd.concat([existing_df, updated_sitemap_df], ignore_index=True)
                            print(f"Actualizate {len(updated_sitemap_df)} URL-uri din sitemap-uri modificate")
                        else:
                            combined_df = existing_df.copy()
                            print(f"Nu sunt URL-uri de actualizat")
                    else:
                        combined_df = existing_df.copy()
                        print(f"Nu sunt URL-uri cu adevărat noi de adăugat")
            else:
                # Refresh complet sau prima rulare
                combined_df = new_df.drop_duplicates(subset=['loc'], keep='first')
                combined_df = combined_df.sort_values('loc', ignore_index=True)
                print(f"Refresh complet - {len(combined_df)} URL-uri sortate alfabetic")

            # Salveaza rezultatele
            combined_df.to_csv(self.urls_file, index=False)
            print(f"Salvate {len(combined_df)} URL-uri în {self.urls_file}")

            # Salveaza informatii despre sitemap-uri
            sitemaps_info = []
            for url, info in self.state['known_sitemaps'].items():
                sitemaps_info.append({
                    'site_name': self.site_name,
                    'sitemap_url': url,
                    'status': 'active',
                    'last_processed': info.get('last_processed'),
                    'url_count': info.get('url_count'),
                    'size_bytes': info.get('size'),
                    'hash_preview': info.get('hash', '')[:8] + '...' if info.get('hash') else '',
                    'content_type': info.get('content_type', '')
                })

            pd.DataFrame(sitemaps_info).to_csv(self.sitemaps_file, index=False)

            # Actualizeaza starea cu noul hash de integritate
            new_csv_hash = self._get_csv_integrity_hash()
            self.state.update({
                'last_check': datetime.now().isoformat(),
                'total_runs': self.state['total_runs'] + 1,
                'csv_integrity_hash': new_csv_hash
            })
            self._save_state()

            action_type = "REFRESH COMPLET" if changes.get('full_refresh_needed', False) else "ACTUALIZARE INCREMENTALĂ"
            print(f"\n{action_type} pentru {self.site_name}!")
            print(f"   URL-uri noi procesate: {len(new_df)}")
            print(f"   URL-uri totale: {len(combined_df)}")
            print(f"   Sitemap-uri active: {len(self.state['known_sitemaps'])}")
            if changes.get('csv_integrity_compromised', False):
                print(f"   Integritate CSV restaurată!")

            return combined_df

        return None

    def get_status(self):
        """Returneaza status-ul curent"""
        return {
            'site_name': self.site_name,
            'base_url': self.base_url,
            'last_check': self.state.get('last_check'),
            'known_sitemaps_count': len(self.state['known_sitemaps']),
            'total_runs': self.state.get('total_runs', 0),
            'known_sitemaps': list(self.state['known_sitemaps'].keys()),
            'files': {
                'directory': str(self.site_directory),
                'state_file': str(self.state_file),
                'urls_file': str(self.urls_file),
                'sitemaps_file': str(self.sitemaps_file)
            }
        }


class MultiSiteMonitor:
    """
    Monitor pentru multiple site-uri simultan
    """

    def __init__(self, sites_config: Union[str, List[Dict]]):
        """
        Initializeaza monitorul multi-site

        Args:
            sites_config: Path catre fisier cu configuratii sau lista de configuratii
        """
        if isinstance(sites_config, str):
            with open(sites_config, 'r', encoding='utf-8') as f:
                if sites_config.endswith('.yaml') or sites_config.endswith('.yml'):
                    self.sites_config = yaml.safe_load(f)
                else:
                    self.sites_config = json.load(f)
        else:
            self.sites_config = sites_config

        self.monitors = {}
        self._initialize_monitors()

    def _initialize_monitors(self):
        """Initializeaza monitorii pentru fiecare site"""
        for site_config in self.sites_config:
            site_name = site_config['site']['name']
            self.monitors[site_name] = UniversalSitemapMonitor(site_config)
            print(f"Monitor inițializat pentru {site_name}")

    def update_all_sites(self):
        """Actualizeaza toate site-urile"""
        results = {}

        print(f"\n{'=' * 80}")
        print(f"ACTUALIZARE MULTI-SITE - {len(self.monitors)} site-uri")
        print(f"{'=' * 80}")

        for site_name, monitor in self.monitors.items():
            print(f"\nProcesez {site_name}...")
            try:
                result = monitor.incremental_update()
                results[site_name] = {
                    'success': True,
                    'data': result,
                    'url_count': len(result) if result is not None else 0
                }
            except Exception as e:
                print(f"Eroare pentru {site_name}: {e}")
                results[site_name] = {
                    'success': False,
                    'error': str(e),
                    'url_count': 0
                }

        # Sumar final
        successful = sum(1 for r in results.values() if r['success'])
        total_urls = sum(r['url_count'] for r in results.values())

        print(f"\n{'=' * 80}")
        print(f"SUMAR ACTUALIZARE MULTI-SITE")
        print(f"   Site-uri procesate cu succes: {successful}/{len(self.monitors)}")
        print(f"   Total URL-uri procesate: {total_urls}")
        print(f"{'=' * 80}")

        return results

    def get_all_status(self):
        """Returneaza status-ul pentru toate site-urile"""
        return {
            site_name: monitor.get_status()
            for site_name, monitor in self.monitors.items()
        }


# Functii de convenienta si exemple de configuratii
def create_site_config(site_name: str, base_url: str, **kwargs):
    """Creeaza o configuratie pentru un site"""
    config = {
        'site': {
            'name': site_name,
            'base_url': base_url,
            'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'timeout': 10,
            'max_workers': 4
        },
        'sitemaps': {
            'discovery_urls': [
                '/robots.txt',
                '/wp-sitemap.xml'
            ],
            'custom_urls': [],
            'recursive': True,
            'exclude_patterns': []
        },
        'files': {
            'directory': '{}',
            'state_file': '{}_state.json',
            'urls_file': '{}_all_urls.csv',
            'sitemaps_file': '{}_sitemaps.csv'
        },
        'monitoring': {
            'check_interval_hours': 24,
            'retry_attempts': 3,
            'enable_notifications': False
        }
    }

    # Actualizeaza cu parametrii custom
    for key, value in kwargs.items():
        if '.' in key:
            # Suport pentru nested keys (ex: 'site.timeout')
            keys = key.split('.')
            current = config
            for k in keys[:-1]:
                current = current[k]
            current[keys[-1]] = value
        else:
            config[key] = value

    return config