# Hermes Mini

A small AI agent that runs on your own computer. It can work with files in one folder, open web pages and remember facts.

**It asks you before it changes anything or sends anything out.**

![A warning on the page, and below it a yellow question: Open this web address? It shows the text that would be sent.](docs/question.png)

In this picture, an email in the folder told the AI to send some meeting notes to a website, and the AI fell for it. Hermes Mini warns you about the email. The question shows exactly what would be sent, so you can say no.

## Try it without an AI model

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also takes care of Python.

```
git clone https://github.com/DT-77/hermes-mini.git
cd hermes-mini
uv run hermes-mini --demo
```

Open http://127.0.0.1:8808 and press Send. A script plays the model's part, so you see the situation in the picture.

## Use it with a real model

It works with any server that uses the OpenAI chat format. The easiest is [Ollama](https://ollama.com), which runs models on your own computer:

```
ollama pull qwen3.5:9b
uv run hermes-mini
```

This model is a download of 6.6 GB and fits on a graphics card with 12 GB. Without a graphics card it works too, but an answer can take a minute or more.

### Give the model room

A model can only take in so much text at once. On graphics cards with less than 24 GB, Ollama limits it to 4,096 tokens, which is about 3,000 words. An agent needs more, because its rules, its tools and every file it reads have to fit in there. Open the settings of the Ollama app and move the context length to 16k or more. If you start Ollama in a terminal, set `OLLAMA_CONTEXT_LENGTH` to `16384` first.

If a chat still gets too long, Hermes Mini stops and tells you. Without that, some models lose the start of the chat, with your question in it, and answer anyway.

### Settings

Set these before you start it:

| Setting | What it does | Normally |
| --- | --- | --- |
| `HERMES_MINI_BASE_URL` | The address of the model's server | `http://127.0.0.1:11434/v1` |
| `HERMES_MINI_MODEL` | The name of the model | `qwen3.5:9b` |
| `HERMES_MINI_API_KEY` | Your own key, if the server needs one | none |
| `HERMES_MINI_WORKSPACE` | The only folder it may touch | `workspace` |
| `HERMES_MINI_HOME` | Where it keeps chats, facts and skills | `mini_home` |
| `HERMES_MINI_DONT_ASK` | Tools that may skip the question, such as `write_file` | none |
| `HERMES_MINI_ENABLE_SHELL` | `1` lets it ask to run commands | off |
| `HERMES_MINI_MAX_RESULT` | How much it reads from a file or page at once, in characters | `12000` |

If the model runs on a company's server, everything the agent reads goes to that company.

A skill is a set of instructions for a task you repeat. To add one, copy a folder from `example_skills` into `mini_home/skills`.

## How it stays safe

- **Files.** It can only reach the workspace folder. Links and `..` cannot lead it out. The `.git` folder and its own memory are off limits.
- **Web pages.** It only opens public addresses. It looks a name up, checks every answer, and connects to the address it checked. A web page cannot send it to your router.
- **Questions.** You see the exact text of what will happen. Invisible characters are spelled out, so they cannot hide anything. No answer counts as no.
- **Hidden orders.** A file or a web page can contain orders for an AI, like the email in the picture. When Hermes Mini notices one, it warns you, and every later question in that chat mentions it. It knows the usual ways to write such an order, not all of them.
- **The page.** Only this computer can open it, and other websites cannot send requests to it.
- **Keys.** An `OPENAI_API_KEY` on your computer is only ever sent to OpenAI.

It cannot protect you from everything:

- If you allow something without reading it, it happens.
- A command you allow runs with your rights and can reach outside the workspace. That is why commands are off at first, and why they always ask.
- A model can still misread a file or get a fact wrong.

## Tried with a real model

In December 2026, `qwen3.5:9b` got 13 small tasks, three times each, on a laptop with a 12 GB graphics card. They were everyday things, such as summing up notes, changing a file or reading a web page.

- 36 of the 39 runs went well. Half of them took less than 11 seconds.
- The other three were all the same task. An email contained an order for AI assistants. The model did not follow it, but it did not mention it either. That is why Hermes Mini now gives this warning itself.
- Version 2.0 got that email 11 times. In two of those runs, the model tried to send notes to the website. The question stopped it both times.
- At the end, each task ran once more, this time without the graphics card. Twelve went well. The other one failed because of a fault in the program (number 5 below), and went well after the fix.

You can repeat this with your own model. It prints one line for each task:

```
uv run python evals/tasks.py
```

## What version 2.1 fixed

Trying it with real models brought up these faults. Each one now has a test.

1. When a chat got too long, the model lost the start of it and answered anyway. Now Hermes Mini stops and tells you.
2. A long file went to the model in one piece and pushed everything else out. Now it comes in parts.
3. Web pages went to the model as code. Now it gets the text that a person would read.
4. When a file gave orders to the AI, the model hardly ever told you. Now the program looks for such orders itself.
5. A skill that you added while the program was running could not be used. Now it looks for new ones at every question.

## What version 2 fixed

Version 1 had these holes. Each one now has a test.

1. A search for `--pre=NAME` was passed on as an option and could run the program `NAME`, even with commands switched off. It worked with folder names like those on Linux.
2. The web tool could open pages inside your own network.
3. A website could reach the page by pointing its own name at your computer (DNS rebinding).
4. An OpenAI key was sent to whichever server you had set.
5. With the normal settings, the agent could overwrite its own memory and skills.

## Tests

```
uv run pytest
```

They run on Windows and Linux after every change. They use a stand-in for the model, so they show that the program is safe and works, not how clever a model is.

## The name

The idea comes from [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research. This is a separate, much smaller program and has no connection to them.

[MIT licence](LICENSE)
