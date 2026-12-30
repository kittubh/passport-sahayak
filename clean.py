from pathlib import Path
from bs4 import BeautifulSoup

for path in Path("data/raw").glob("*.html"):
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    article = soup.find(id="process-article")
    if article is None:
        print("Article bhetiyena:", path.name)
        continue

    for row in article.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
        row.replace_with(" | ".join(cells) + "\n")
    for br in article.find_all("br"):
        br.replace_with("\n")
    for p in article.find_all("p"):
        p.append("\n")

    lines = [" ".join(line.split()) for line in article.get_text().splitlines()]
    text = "\n".join(line for line in lines if line)

    Path("data/clean", path.stem + ".txt").write_text(text, encoding="utf-8")
    print("\n=====", path.name, "=====")
    print(text[:800])