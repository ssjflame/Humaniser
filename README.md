# Humaniser

A local-first writing workspace for changing tone, inspecting AI-detector signals, and comparing wording with a source. The frontend is a self-contained HTML page served by Python. There are no API keys or hosted inference services.

## Start here

1. Install [Python 3.12](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download). On Linux, ensure your Python installation includes `venv` support. Allow about **15 GB of disk space** and preferably **16 GB of RAM** for both workflows.
2. Download and extract the matching setup bundle from [Releases](../../releases/latest). Run the launcher:

   | Platform | Launcher |
   | --- | --- |
   | macOS (Apple silicon) | Double-click `Start Humaniser.command` |
   | Windows x64 | Double-click `Start Humaniser.cmd` |
   | Linux x64 | `./start-humaniser.sh` (or `sh start-humaniser.sh`) |

   The first run installs the Python dependencies and downloads about **3.5 GB** of detector weights. Later runs reuse the files. The browser normally opens at `http://127.0.0.1:8184/`; keep the launcher window open.
3. To use **Rewrite**, download the Q4 model once. Start the Ollama app or run `ollama serve` in a separate terminal if it isn't already running, then run:

   ```sh
   ollama pull hf.co/jialinyyzz/humanizer-GGUF:Q4_K_M
   ```

   That model is about **7.6 GB**. Humaniser starts Ollama on demand for rewrites if needed and stops only the instance it started. It unloads the model after a completed rewrite. **Scan** and **Similarity** do not require Ollama. After setup, all three features work without internet access.

## Tools

- **Scan:** Desklib Academic and tropa-mini score paragraphs or passages of up to 100 words. Click a highlighted passage to inspect the two scores and tropa-mini's four class scores. The percentages show the share of words in each result category, not how much of a document was actually written by AI. The rules are not calibrated for these passages and do not predict Turnitin or Pangram.
- **Rewrite:** Natural, Casual, Formal, Academic, Concise, or Plain English. Long drafts split near paragraph boundaries. The model runs in low-memory mode and the app flags possible changes to numbers, quotes, links, common numeric citations, identifiers, and some British spellings. These checks do not verify meaning. Copy the rewrite, put it in the editor, or download it as `.txt`.
- **Rewrite & rescan:** Start from a scan. Choose stronger flags, weaker agreement, disputed passages, or all three, and a style. The app tries at most two rounds. It retains a candidate only when combined signal coverage falls without increasing stronger or unscored coverage. If no checked candidate improves that metric, it retains the previous text. A lower detector score is not proof of human authorship or better writing.
- **Similarity:** Compares a draft only against the reference text you paste. It highlights runs of at least eight matching words, ignoring case and punctuation, and shows overlap by word count. It does not search the web or other submissions, detect paraphrased copying, or judge whether a matching quote was cited. Web-wide plagiarism search is out of scope.

## Models

| Purpose | Model |
| --- | --- |
| Rewriting | [Jialin Humanizer, Gemma 4 12B Q4_K_M](https://huggingface.co/jialinyyzz/humanizer-GGUF) via Ollama |
| Academic detection | [Desklib Academic v1.01](https://huggingface.co/desklib/ai-text-detector-academic-v1.01) via Transformers |
| Second detector | [tropa-mini](https://huggingface.co/wasitaigeneratedcom/tropa-mini-ai-text-detector) via Transformers |

Model weights are fetched from their publishers, not bundled or redistributed. They retain their upstream licenses. The rewrite model and detector processes are not kept loaded together by Humaniser. Drafts aren't written to disk by the server; completed jobs remain in process memory until replaced or the server stops. Browser copy/download actions are explicit.

## Run from source or self-host privately

Clone the repo or extract a release on the host. Make sure Python and (for Rewrite) Ollama are installed. From the project directory:

```sh
python3.12 bootstrap.py --setup-only
python3.12 bootstrap.py --no-browser
```

On Windows use `py -3.12` in place of `python3.12`. The server binds to loopback and handles one job at a time. For private access to a remote host, use an SSH tunnel rather than exposing this single-user server to the public internet:

```sh
ssh -N -L 8184:127.0.0.1:8184 your-user@your-host
```

Then open `http://127.0.0.1:8184/` locally. GitHub Pages cannot run the Python and Ollama backends. A public multi-user deployment would need authentication, isolated queues, rate limits, and a clear retention policy.

## Tests

```sh
python3 -B -m unittest discover -s tests -v
```

The portable test suite needs no weights. Use a real model run to verify inference after setup.
