import urllib.request
import re

url = 'https://drive.google.com/drive/folders/1e1VgKjs9i63zngZmSPEAPqgcDLHTyK48?usp=sharing'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
try:
    html = urllib.request.urlopen(req).read().decode('utf-8')
    print('Length:', len(html))
    title = re.findall(r'<title>(.*?)</title>', html)
    print('Title:', title)
    # find filenames or patterns
    items = set(re.findall(r'\[\"([^\"]+?\.(?:xlsx|csv|ipynb|jpg|png|zip|pth|pdf|docx|txt))\"', html, re.IGNORECASE))
    print('Found files:', items)
    # let's look for any strings that look like filenames or folders
    raw_matches = set(re.findall(r'\"([a-zA-Z0-9_\-\.\s]{3,50}\.(?:xlsx|csv|ipynb|jpg|png|zip|pth|pdf|docx))\"', html, re.IGNORECASE))
    print('Raw matches:', raw_matches)
except Exception as e:
    print('Error:', e)
