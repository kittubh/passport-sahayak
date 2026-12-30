from bs4 import BeautifulSoup

with open("data/raw/documents.html", encoding="utf-8") as f:
    soup = BeautifulSoup(f.read(), "html.parser")

article = soup.find(id="process-article")

for br in article.find_all("br"):
    br.replace_with("\n")
for p in article.find_all("p"):
    p.append("\n")

lines = [" ".join(line.split()) for line in article.get_text().splitlines()]
text = "\n".join(line for line in lines if line)

with open("data/clean/documents.txt", "w", encoding="utf-8") as f:
    f.write(text)

print(text[:600])