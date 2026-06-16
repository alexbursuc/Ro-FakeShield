
class Domeniu:

    def __init__(self, nume, subdomenii):
        self.nume = nume
        self.subdomenii = subdomenii

    def __repr__(self):
        return f"<Domeniu: {self.nume}>"

    def afiseaza(self):
        print(f"{self.nume}")
        for s in self.subdomenii:
            print(f"   - {s}")


DOMENII = [
    Domeniu("Politică și guvernare", [
        "Administrație publică",
        "Alegeri și partide politice",
        "Legislație și justiție",
        "Declarații politice",
        "Politici publice",
        "Transparență și guvernare deschisă",
        "Corupție și integritate"
    ]),

    Domeniu("Economie și finanțe", [
        "Buget, taxe și impozite",
        "Piața muncii",
        "Inflație și prețuri",
        "Energie și resurse",
        "Comerț și investiții",
        "Fonduri europene",
        "Sisteme bancare și creditare"
    ]),

    Domeniu("Sănătate", [
        "Sistem medical și asigurări",
        "Pandemii, vaccinuri și boli infecțioase",
        "Medicină alternativă și pseudoștiință",
        "Politici de sănătate publică",
        "Spitale, medici și infrastructură medicală"
    ]),

    Domeniu("Mediu și climă", [
        "Schimbări climatice",
        "Energie verde și emisii",
        "Poluare și protecția mediului",
        "Agricultură durabilă",
        "Resurse naturale",
        "Conservarea biodiversității"
    ]),

    Domeniu("Știință și tehnologie", [
        "Inovație și cercetare științifică",
        "Inteligență artificială și robotică",
        "Spațiu și astronomie",
        "Tehnologie medicală",
        "Fizică, chimie și biologie",
        "Dezinformare științifică și teorii conspiraționiste"
    ]),

    Domeniu("Educație și cultură", [
        "Sistem educațional",
        "Universități și cercetare academică",
        "Politici educaționale",
        "Cultură și artă",
        "Patrimoniu și istorie",
        "Mass-media educațională"
    ]),

    Domeniu("Drepturi și societate", [
        "Drepturile omului",
        "Egalitate de gen și diversitate",
        "Minorități și incluziune socială",
        "Libertate de exprimare",
        "Justiție socială",
        "Migrație și refugiați"
    ]),

    Domeniu("Afaceri externe și geopolitică", [
        "Relații internaționale",
        "Uniunea Europeană",
        "NATO și securitate globală",
        "Rusia, China și politica externă",
        "Diplomație și tratate internaționale",
        "Conflicte militare și crize umanitare"
    ]),

    Domeniu("Media și dezinformare", [
        "Fake news și manipulare informațională",
        "Propagandă și narațiuni false",
        "Analiză media și verificarea surselor",
        "Influență online și rețele sociale",
        "Clickbait și știri senzaționale",
        "Verificare de fapte (fact-checking)"
    ]),

    Domeniu("Siguranță și criminalitate", [
        "Corupție și anchete",
        "Criminalitate organizată",
        "Ordine publică și poliție",
        "Securitate cibernetică",
        "Fraude și escrocherii online",
        "Terorism și amenințări interne"
    ]),

    Domeniu("Inovație și digitalizare", [
        "Transformare digitală",
        "E-guvernare și open data",
        "Blockchain și criptomonede",
        "Start-up-uri și tehnologie emergentă",
        "Fintech și automatizare",
        "Educație digitală"
    ]),

    Domeniu("Cultură populară și divertisment", [
        "Celebrități și influenceri",
        "Film, muzică și televiziune",
        "Evenimente sportive",
        "Tendințe sociale și virale"
    ]),
]

