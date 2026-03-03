# MIQ — Setup Guide

## 1. Clone / download the project

```bash
git clone https://github.com/REZ0AN/miq.git
cd miq
```

---

## 2. Create a virtual environment

```bash
python -m venv .venv

# activate it
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Set up your `.env`

Copy the example and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here

CACHE_FILE="search_cache.json"
SESSION_FILE="session_memory.json" 

CACHE_TTL_SECS=21600
MEMORY_WINDOW=5
MODEL=<your_preferred_model>
INTENT_MODEL=<your_preferred_model>
MAX_RESULTS=5
QUIT_CMDS=quit,exit,q,bye
```

Get your keys here:
- Groq → https://console.groq.com
- Tavily → https://app.tavily.com

---

## 5. Make it a global CLI command

### macOS / Linux

Add a shell alias to your `~/.bashrc` or `~/.zshrc`:

```bash
alias miq='/path/to/miq/.venv/bin/python /path/to/miq/miq.py'
```

Then reload your shell:

```bash
source ~/.zshrc   # or ~/.bashrc
```

Or make it executable and symlink it:

```bash
chmod +x miq.py
ln -s /path/to/miq/miq.py /usr/local/bin/miq
```

Add this shebang as the **first line** of `miq.py` for the symlink to work:

```python
#!/usr/bin/env python3
```

### Windows

Add a `miq.bat` file somewhere on your `PATH` (e.g. `C:\Windows\System32\`):

```bat
@echo off
C:\path\to\miq\.venv\Scripts\python.exe C:\path\to\miq\miq.py %*
```

---

## 6. Run it

```bash
miq                        # interactive loop
```

---

## Files created at runtime

| File | Purpose |
|---|---|
| `session_memory.json` | Persists last 5 chat exchanges across runs |
| `search_cache.json` | Caches Tavily search results for 6 hours |

Both files are created automatically on first run. Add them to `.gitignore`:

```
session_memory.json
search_cache.json
.env
```