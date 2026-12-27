# Humaniser

A local-first writing workspace that fits on one screen. Use it to rewrite text in different styles (always in British English), see which passages AI detectors flag, and check your wording against online sources, with ready-made citations.

```
Humaniser/
├── Start Humaniser.command   ← macOS launcher (each download has only its own)
├── README.md
├── LICENSE                   ← MIT
├── outputs/                  ← created only if you tick "Save to outputs/"
└── app/                      ← code, page, tests; models download here
```

## Start here

1. Install [Python 3.12](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download). On Linux, check that your Python includes `venv`. You'll need about **15 GB of free disk space** and ideally **16 GB of RAM**.
2. Download the bundle for your system from [Releases](../../releases/latest), extract it, and run the launcher:

   | Platform | Download | Launcher |
   | --- | --- | --- |
   | macOS (Apple silicon) | `Humaniser-macOS.zip` | Double-click `Start Humaniser.command` |
   | Windows x64 | `Humaniser-Windows.zip` | Double-click `Start Humaniser.cmd` |
   | Linux x64 | `Humaniser-Linux.tar.gz` | `./start-humaniser.sh` |

   The first run installs the Python packages and downloads about **3.5 GB** of detector models into `app/models/`. After that, it starts straight away. The app opens at `http://127.0.0.1:8184/`. Keep the launcher window open while you use it.
3. Rewrite needs a model downloaded once through Ollama (about **7.6 GB**):

   ```sh
   ollama pull hf.co/jialinyyzz/humanizer-GGUF:Q4_K_M
   ```

   Humaniser starts Ollama when a rewrite needs it and stops it again afterwards. Scan does not need Ollama.

## Tools

- **Rewrite:** six styles (Natural, Casual, Formal, Academic, Concise, Plain English), always in British English spelling and vocabulary. The optional **Target words** box asks the model to aim for a length; leave it on *Auto* to let the model decide. The target is approximate, and the model won't add facts to pad out the text. Tick **Save to outputs/** to save each result as a new `.txt` file in `outputs/`. This is off by default, and existing files are never overwritten.
- **Scan:** Desklib Academic and tropa-mini score each paragraph or passage. Click a highlighted passage to see its scores. The percentages show how many words fall into each category, not how likely it is that AI wrote them, and they don't predict Turnitin or Pangram results.
- **Rewrite & rescan:** after a scan, choose which flagged passages to rewrite (stronger, weaker, disputed or all). The app runs up to two rounds and keeps a new version only if it reduces how much of the text is flagged.
- **Similarity → Online sources:** takes short sampled phrases from your draft, searches for them online, and highlights runs of eight or more matching words. For each matched source, it gives a citation in **APA 7, MLA 9, Chicago or Harvard** for you to copy. Nothing is sent until you tick the consent box. By default it searches **English Wikipedia** (no key needed). To search the whole web, set a free [Brave Search API](https://brave.com/search/api/) key before starting: `export BRAVE_SEARCH_API_KEY=...` (on Windows, `set BRAVE_SEARCH_API_KEY=...`).
- **Similarity → Compare pasted source:** checks the draft only against text you paste in.
- **History:** your last five rewrites are kept in this browser, along with the current draft, so a refresh or accidental close won't lose them. Clear them from the History dialog.
- **Chat text check:** before scanning, rewriting or checking similarity, Humaniser looks for things that often come along when you copy a whole chat message: the original prompt ("write me a 2k word essay…"), AI planning notes ("I'm weighing whether to…") and reply framing ("Here's your essay…", "Want me to…"). If it finds any, it shows them and lets you remove them, keep everything, or cancel. Nothing is removed without asking.
- **Stop and refresh:** a running job can be stopped from the progress bar. Refreshing the page while a job runs reconnects to it.

The online check only finds exact wording in the phrases it samples. It doesn't search student-paper databases (unlike Turnitin), and it can't spot paraphrased copying. A match doesn't prove plagiarism, and no match doesn't prove your text is original. Check each source before citing it.

## Models

| Purpose | Model |
| --- | --- |
| Rewriting | [Jialin Humanizer, Gemma 4 12B Q4_K_M](https://huggingface.co/jialinyyzz/humanizer-GGUF) via Ollama |
| Academic detection | [Desklib Academic v1.01](https://huggingface.co/desklib/ai-text-detector-academic-v1.01) via Transformers |
| Second detector | [tropa-mini](https://huggingface.co/wasitaigeneratedcom/tropa-mini-ai-text-detector) via Transformers |

Model weights are downloaded from their publishers and keep their original licences. Rewrite and Scan run entirely on your computer; only the online similarity check uses the internet.

## Run from source or self-host privately

```sh
python3.12 app/bootstrap.py --setup-only
python3.12 app/bootstrap.py --no-browser
```

On Windows, use `py -3.12` instead of `python3.12`. The server only listens on your own computer and runs one job at a time. To use it from another device, connect through an SSH tunnel instead of exposing it to the internet:

```sh
ssh -N -L 8184:127.0.0.1:8184 your-user@your-host
```

## Tests

```sh
cd app && python3 -B -m unittest discover -s tests -v
```

## Licence

Humaniser's code is released under the [MIT Licence](LICENSE). The downloaded models are not part of this repository and keep their own licences (see the links above).
