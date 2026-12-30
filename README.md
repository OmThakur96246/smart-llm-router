# Smart LLM Router

An API that sends easy questions to a free local model and hard questions to a stronger paid model, then measures the money saved and the quality lost.

## Results

100 test questions with known answers. Cheap model: Llama 3.2 3B on a laptop CPU. Strong model: Claude Haiku 5.5.

| Strategy | Correct | USD per 1,000 questions | Saved | Average time | p95 time | Sent too low | Sent too high |
|---|---|---|---|---|---|---|---|
| Always cheap | 71% | 0 | 100% | 10.0 s | 27.3 s | 29% | 0% |
| Routed by rules | 86% | 0.020 | 72% | 7.3 s | 22.8 s | 14% | 13% |
| Routed by classifier | 91% | 0.045 | 38% | 4.7 s | 12.0 s | 9% | 22% |
| Always strong | **100%** | 0.072 | 0% | **1.3 s** | **2.6 s** | 0% | 71% |

**With these two models, routing is not worth it.** Haiku answered everything correctly, was the fastest, and costs 7 cents per 1,000 questions, so there is almost nothing to save. Routing makes sense when the strong model is expensive. The classifier was more accurate than the rules, but it also sent more questions to the paid model.

- **Sent too low:** the cheap model got it wrong and the strong one got it right.
- **Sent too high:** the cheap model would have been right too.
- **Cache, tested separately:** a repeated question took 0.001 s instead of 7.6 s and cost nothing. The table does not include any cache savings.

## Screenshots

**Playground:** type a prompt and see its difficulty score, the model it went to, the cost and where the time went.

![The playground, showing the path of one prompt to the local model](docs/playground.png)

**Evaluate:** the four strategies on the 100 test questions. Move the limit to trade cost against correct answers.

![Table and chart comparing the four strategies](docs/evaluate.png)

**Models and rules:** choose the small and large model, or connect your own with an API key.

![Model cards, the list of models and the form to connect a new one](docs/models.png)

**Traffic:** real requests from the log, with spend, savings and response times.

![Four logged requests with total spend and response times](docs/traffic.png)

## How it works

```mermaid
flowchart LR
    A[Prompt] --> B{Asked before?}
    B -- yes --> C[Saved answer]
    B -- no --> D{Budget left?}
    D -- no --> F[Llama 3.2 3B, free]
    D -- yes --> E{Router: difficulty}
    E -- below 30 --> F
    E -- 30 or more --> G[Claude Haiku 5.5]
    F -. fails .-> G
    G -. fails .-> F
    F & G --> H[(Log: cost, time, choice)]
```

- **Rules:** points for length, code, maths, several steps and reasoning words, and minus points for simple lookups.
- **Classifier:** logistic regression on the same features. It predicts the chance that the cheap model gets the question wrong. It was trained on 100 separate questions.

## Setup (Windows, with Python 3.11 and Ollama installed)

```powershell
cd backend; python -m venv .venv; .venv\Scripts\pip install -r requirements.txt
ollama pull llama3.2:3b; copy .env.example .env   # then put your OpenRouter key in .env
.venv\Scripts\python -m uvicorn app.main:app
```

Open http://localhost:8000. Without a key, only the local model answers. Opening the HTML file directly shows a demo with simulated numbers.

**With Docker** (Ollama still runs on your computer), from the main folder:

```powershell
docker build -t smart-llm-router .
docker run -p 127.0.0.1:8000:8000 --env-file backend/.env -v llm-router-data:/data smart-llm-router
```

Keep the `-v` part. It stores the request log, and without it the budget starts again from zero with each new container.

## Add your own models

Open **Models and rules**, then **Connect a model**. It supports OpenRouter, Claude, OpenAI, Google Gemini, Groq, Mistral, DeepSeek, Together AI, xAI and any OpenAI-style URL.

1. Choose the provider, paste your key and load its models.
2. Choose a model and check its prices. The budget depends on them.
3. Test it, add it, then choose it as the small or large model.

Added models and their keys are saved as plain text in `backend/custom_models.json`, which Git ignores. Do not share that file. The results above and the classifier are only for the two built-in models.

## Use the API

```powershell
Invoke-RestMethod http://localhost:8000/chat -Method Post -ContentType application/json -Body '{"message": "What is an API?"}'
```

Optional fields: `strategy` (`learned`, `rules` or `large`; default `learned`), `large_from` (0 to 101, default 30) and `use_cache`. Other addresses: `/api/state`, `/api/logs`, `/api/eval` and `/docs`.

## Tests and evaluation

From the `backend` folder:

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python eval\run_eval.py
```

The evaluation reuses the replies saved in `eval/replies`, so running it again is free. Delete that folder to ask the models again. It lists every wrong or loosely accepted answer, so a person can check the grading.

## Files

| File | Does |
|---|---|
| `backend/app/main.py` | API endpoints, and serves the page |
| `backend/app/router.py` | Scores a prompt and picks a model |
| `backend/app/models.py` | Models, prices, retry and fallback |
| `backend/app/external.py` | Models added on the page, and their keys |
| `backend/app/db.py` | Cache and request log in SQLite |
| `backend/eval/run_eval.py` | Asks, grades, trains and compares |
| `ui/smart-llm-router-ui.html` | The page |

## What failed and why

- **The strong model was too good for this test.** The plan was to use Claude Opus 5.6 as the strong model. There was no credit for it, so Haiku took its place. Haiku then got 100%, which means these questions cannot show whether an even stronger model would help.
- **The rules look at words, not difficulty.** "What is the sum of all prime numbers below 60?" looks like a simple lookup, so it goes to the cheap model, which gets it wrong. That is the main reason for the questions sent too low.
- **The first grader was unfair to the cheap model.** It rejected right answers such as "A hexagon has six sides" because it expected only "6". It was fixed after reading the failed answers. The same rules grade both models.
- **Two smarter routers did not help.** Using the meaning of the prompt (embeddings) and using the local model's own confidence were both tried on the training questions. Neither beat the simple classifier. The local model is often confidently wrong.
- **`localhost` was slow on Windows.** Connecting through `127.0.0.1` saved about 1.7 seconds per local answer in a small test of 6 questions. The times in the table were measured before this fix.
- **The local model was the slow one.** It ran on a laptop CPU, so the free choice took about 8 times as long.

## Limitations and next steps

- 100 questions show large differences, not small ones.
- An AI model (Claude) wrote the questions and answers. Calculated answers were checked with code, but no person has checked them all.
- Every question has one short, checkable answer. This does not measure writing or advice.
- The limit of 30 was chosen before the test. Moving it on the Evaluate page tunes it on the test questions, so expect worse results on new ones.
- "$0" for the local model leaves out electricity and the computer.
- If the local model fails, the prompt goes to the paid model through OpenRouter. Do not use this app for text that must stay on your computer.
- A repeated question gets the same saved answer for 24 hours, even if the facts have changed. Change `CACHE_HOURS` in `backend/.env` to shorten this.
- Prompts and answers are stored unencrypted in `backend/router.db`. Delete the file to erase them.
- Next: harder questions and a more expensive strong model, to see when routing pays off.

## License

MIT. See [LICENSE](LICENSE).
