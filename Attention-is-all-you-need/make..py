import urllib.request
url = "https://www.gutenberg.org/files/11/11-0.txt"
urllib.request.urlretrieve(url, "corpus.txt")