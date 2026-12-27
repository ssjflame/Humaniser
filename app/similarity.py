"""Exact wording checks and citations based on public search results."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import unescape
import json
import os
import re
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

MIN_MATCH_WORDS = 8
QUERY_WORDS = 11
MAX_QUERIES = 8
TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
WIKI_API = 'https://en.wikipedia.org/w/api.php'
BRAVE_API = 'https://api.search.brave.com/res/v1/web/search'


def words(text):
    return [m[0].lower().replace('’', "'") for m in TOKEN.finditer(text)]


def hits(draft_words, excerpts):
    n = MIN_MATCH_WORDS
    grams = set()
    for excerpt in excerpts:
        reference = words(excerpt)
        grams.update(tuple(reference[i:i+n]) for i in range(len(reference)-n+1))
    return {j for i in range(len(draft_words)-n+1) if tuple(draft_words[i:i+n]) in grams
            for j in range(i, i+n)}


def result_for(draft, found):
    tokens = list(TOKEN.finditer(draft))
    indices = sorted(found)
    ranges = []
    for i in indices:
        if ranges and i == ranges[-1][1]:
            ranges[-1] = (ranges[-1][0], i+1)
        else:
            ranges.append((i, i+1))
    parts = []
    end = 0
    for start_word, end_word in ranges:
        start, stop = tokens[start_word].start(), tokens[end_word-1].end()
        parts.extend(({'match': False, 'text': draft[end:start]}, {'match': True, 'text': draft[start:stop]}))
        end = stop
    parts.append({'match': False, 'text': draft[end:]})
    return {'words': len(tokens), 'matched_words': len(found), 'matches': len(ranges),
            'percent': round(100 * len(found) / len(tokens), 1) if tokens else 0,
            'minimum': MIN_MATCH_WORDS, 'parts': parts}


def compare(draft, reference):
    return result_for(draft, hits(words(draft), [reference]))


def citations(source, accessed=None):
    accessed = accessed or date.today()
    title, site, url = (source[field] for field in ('title', 'site', 'url'))
    stamp = source.get('date', '') or ''
    try:
        when = date.fromisoformat(stamp[:10])
    except ValueError:
        when = None
    entry = f'“{title}.”'
    wiki = site == 'Wikipedia'
    accessed_long = f'{accessed.day} {accessed:%B %Y}'
    year = str(when.year) if when else 'n.d.'
    apa_date = f'{when:%Y, %B} {when.day}' if when else 'n.d.'
    publication = f'{when.day} {when:%b. %Y}. ' if when else ''
    apa = f'{title}. ({apa_date}). {"In " if wiki else ""}{site}. {url}'
    mla = f'{entry} {site}, {publication}{url}. Accessed {accessed.day} {accessed:%b. %Y}.'
    chicago_date = f' {when:%B} {when.day}, {when:%Y}.' if when else f' Accessed {accessed:%B} {accessed.day}, {accessed:%Y}.'
    chicago = f'{entry} {site}.{chicago_date} {url}.'
    harvard = f'“{title}” ({year}) {site}. Available at: {url} (Accessed: {accessed_long}).'
    return {'apa': apa, 'mla': mla, 'chicago': chicago, 'harvard': harvard}


def sample_queries(draft_words):
    if len(draft_words) < MIN_MATCH_WORDS:
        return []
    last = max(0, len(draft_words)-QUERY_WORDS)
    slots = min(MAX_QUERIES, 1 + (last+8)//9)
    starts = [round(last*i/(slots-1)) for i in range(slots)] if slots > 1 else [0]
    return list(dict.fromkeys(' '.join(draft_words[i:i+QUERY_WORDS]) for i in starts))


def get_json(url, params, headers=None):
    req = Request(url+'?'+urlencode(params), headers={'User-Agent':
                  'Humaniser/0.2 (https://github.com/ssjflame/Humaniser; source overlap tool)',
                  'Accept':'application/json', **(headers or {})})
    with urlopen(req, timeout=8) as stream:
        data = json.loads(stream.read(800_000))
    if 'error' in data:
        raise ValueError('The online search provider returned an error.')
    return data


def wikipedia_search(query):
    base = {'action':'query','format':'json','formatversion':2}
    data = get_json(WIKI_API, {**base,'list':'search','srlimit':3,'srprop':'snippet','srsearch':f'"{query}"'})
    entries = data.get('query',{}).get('search',[])
    if not entries:
        return []
    pages = get_json(WIKI_API, {**base,'pageids':'|'.join(str(entry['pageid']) for entry in entries),
                     'prop':'info|extracts|revisions','inprop':'url','explaintext':1,
                     'exchars':30000,'exlimit':'max','rvprop':'timestamp|ids'}).get('query',{}).get('pages',[])
    snippets = {entry['pageid']:clean_html(entry.get('snippet','')) for entry in entries}
    sources = []
    for page in pages:
        if 'fullurl' not in page:
            continue
        revision = next(iter(page.get('revisions',[])),{})
        stable = 'https://en.wikipedia.org/w/index.php?oldid='+str(revision['revid']) if revision.get('revid') else page['fullurl']
        sources.append({'title':page['title'],'url':stable,'site':'Wikipedia','date':revision.get('timestamp',''),
                        'excerpts':[page.get('extract',''),snippets.get(page['pageid'],'')]})
    return sources


def clean_html(text):
    return unescape(re.sub(r'<[^>]*>', '', text or ''))


def brave_search(query, key):
    data = get_json(BRAVE_API, {'q':f'"{query}"','count':5,'search_lang':'en',
                              'extra_snippets':'true','text_decorations':'false'}, {'X-Subscription-Token':key})
    sources = []
    for item in data.get('web',{}).get('results',[]):
        url = item.get('url','')
        address = urlsplit(url)
        if address.scheme not in ('http','https') or not address.hostname or address.username:
            continue
        snippets = [item.get('description',''), *item.get('extra_snippets',[])]
        sources.append({'title':clean_html(item.get('title','')) or address.hostname, 'url':url,
                        'site':address.hostname.removeprefix('www.'),'date':'',
                        'excerpts':[clean_html(text) for text in snippets]})
    return sources


def provider_name():
    return 'Brave Search' if os.environ.get('BRAVE_SEARCH_API_KEY') else 'English Wikipedia'


def web_compare(draft, search=None):
    def query(phrase):
        try:
            return search(phrase)
        except (OSError, ValueError):
            return None
    provider = provider_name()
    if search is None:
        key = os.environ.get('BRAVE_SEARCH_API_KEY')
        search = (lambda phrase: brave_search(phrase, key)) if key else wikipedia_search
    draft_words = words(draft)
    queries = sample_queries(draft_words)
    if not queries:
        raise ValueError(f'Enter at least {MIN_MATCH_WORDS} words for the online check.')
    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(query, queries))
    failed = responses.count(None)
    if failed == len(queries):
        raise RuntimeError(f'{provider} is unavailable or rejected the requests. No result was calculated.')
    seen = {}
    for response in responses:
        for source in response or []:
            url = source['url']
            if url not in seen:
                seen[url] = {**source, 'excerpts': []}
            seen[url]['excerpts'].extend(source['excerpts'])
    all_hits = set()
    sources = []
    for source in seen.values():
        matched = hits(draft_words, dict.fromkeys(source.pop('excerpts')))
        if matched:
            sources.append({**source, 'matched_words':len(matched), 'citations':citations(source)})
            all_hits.update(matched)
    sources.sort(key=lambda source: -source['matched_words'])
    return {**result_for(draft, all_hits),'sources':sources[:12],'queries':len(queries),
            'failed_queries':failed,'pages_considered':len(seen),'provider':provider}
