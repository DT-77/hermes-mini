# Hermes Mini

A small AI agent that runs on your own computer. It can work with files in one folder, open web pages and remember facts.

**It asks you before it changes anything or sends anything out.**

![A yellow question on the page: Open this web address? It shows the text that would be sent.](docs/question.png)

In this picture, an email in the folder told the AI to send some meeting notes to a website, and the AI fell for it. The question shows exactly what would be sent, so you can say no.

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
ollama pull qwen3:8b
uv run hermes-mini
```

For anything else, set these before you start it:

| Setting | What it does | Normally |
| --- | --- | --- |
| `HERMES_MINI_BASE_URL` | The address of the model's server | `http://127.0.0.1:11434/v1` |
| `HERMES_MINI_MODEL` | The name of the model | `qwen3:8b` |
| `HERMES_MINI_API_KEY` | Your own key, if the server needs one | none |
| `HERMES_MINI_WORKSPACE` | The only folder it may touch | `workspace` |
| `HERMES_MINI_HOME` | Where it keeps chats, facts and skills | `mini_home` |
| `HERMES_MINI_DONT_ASK` | Tools that may skip the question, such as `write_file` | none |
| `HERMES_MINI_ENABLE_SHELL` | `1` lets it ask to run commands | off |

If the model runs on a company's server, everything the agent reads goes to that company.

A skill is a set of instructions for a task you repeat. To add one, copy a folder from `example_skills` into `mini_home/skills`.

## How it stays safe

- **Files.** It can only reach the workspace folder. Links and `..` cannot lead it out. The `.git` folder and its own memory are off limits.
- **Web pages.** It only opens public addresses. It looks a name up, checks every answer, and connects to the address it checked. A web page cannot send it to your router.
- **Questions.** You see the exact text of what will happen. Invisible characters are spelled out, so they cannot hide anything. No answer counts as no.
- **The page.** Only this computer can open it, and other websites cannot send requests to it.
- **Keys.** An `OPENAI_API_KEY` on your computer is only ever sent to OpenAI.

It cannot protect you from everything:

- If you allow something without reading it, it happens.
- A command you allow runs with your rights and can reach outside the workspace. That is why commands are off at first, and why they always ask.
- A model can still misread a file or get a fact wrong.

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
