# Cloud notes 01: Docker

Step 1 of 6 on our way to AWS. Goal: run IDSS the same way on any machine with one command.

Files we made:

| File | Job |
|---|---|
| [`deploy/docker/Dockerfile.api`](../../deploy/docker/Dockerfile.api) | Recipe for the FastAPI image |
| [`deploy/docker/Dockerfile.ui`](../../deploy/docker/Dockerfile.ui) | Recipe for the Streamlit image |
| [`deploy/docker/docker-compose.yml`](../../deploy/docker/docker-compose.yml) | Starts both together |
| [`.dockerignore`](../../.dockerignore) | Files that are never sent to the build |

```text
 your browser
     │ http://localhost:8501
     ▼
┌──────────┐   http://api:8000   ┌──────────┐      ┌──────────────────┐
│ ui       │ ──────────────────▶ │ api      │ ───▶ │ volume           │
│ Streamlit│   Docker network    │ FastAPI  │      │ idss_workspace   │
└──────────┘                     └──────────┘      └──────────────────┘
                                      ▲
                                      └── .env (read when the container starts)
```

## 1. Containers vs virtual machines

A **virtual machine** is a full computer in software. It has its own operating system and its own kernel (the core of
the OS that talks to the hardware).

A **container** is a normal process that is isolated from the others. It has its own files, network and users, but it
**shares the kernel** of the host.

| | Virtual machine | Container |
|---|---|---|
| Contains | Full OS + app | App + its libraries |
| Kernel | Its own | Shared with the host |
| Start time | Often a minute or so | Often about a second, plus the app's own start time |
| Size | Usually gigabytes | Usually smaller |
| Isolation | Stronger | Weaker, because the kernel is shared |

Our containers are Linux, but our laptops run Windows. So Docker Desktop runs one small Linux VM (through WSL 2), and
all our containers share that VM's kernel. On AWS, an EC2 server is a VM, and we can run containers inside it.

## 2. Image vs container

- An **image** is a read-only package: files, settings and a start command. Like a class in Python.
- A **container** is a running (or stopped) copy of an image. Like an object made from that class.

One image can start many containers. Each container gets a thin writable layer on top. When you remove the container,
that layer is gone. That is why we need a volume (section 7).

## 3. Dockerfile.api, line by line

```dockerfile
FROM python:3.12-slim
```
Start from the official Python 3.12 image. `slim` is a small Debian Linux without compilers, curl and other extras.
Smaller means faster downloads and fewer packages that can have security holes.

```dockerfile
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
```
Two settings for Python. The first stops Python writing `.pyc` cache files while the app runs. The second prints output
immediately, so `docker compose logs` shows it live. `\` continues the line.

```dockerfile
WORKDIR /app
```
Create `/app` and make it the current folder for every later line, and for the running app.

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
Copy only the list of packages, then install them. `RUN` runs a command **at build time**. `--no-cache-dir` does not
keep the downloaded files, so the image is smaller. We use `requirements.txt` (runtime only), not
`requirements-dev.txt` (pytest, ruff, Playwright).

```dockerfile
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
```
Install `libgomp1`, a Linux library that LightGBM needs to use many CPU cores. It is one `RUN` with `&&` on purpose:
each `RUN` makes a layer, and deleting files in a *later* layer does not make the earlier one smaller. `-y` answers
"yes", and `--no-install-recommends` skips optional packages.

```dockerfile
RUN useradd --create-home --uid 1000 idss \
    && install -d -o idss -g idss /app/workspace
```
Create a normal user called `idss` with user id 1000 and a home folder (some libraries keep caches there). Then create
`/app/workspace`, owned by that user. This is the only folder in `/app` that the app can write to.

```dockerfile
COPY configs/ configs/
COPY data/knowledge/ data/knowledge/
COPY idss/ idss/
COPY api/ api/
```
Copy only the code the API needs. We list folders instead of `COPY . .`, so a new file in the repo never enters the
image by accident. These files belong to root, so the app can read its code but not change it.

```dockerfile
USER idss
```
From here on, run as `idss`, not as root.

```dockerfile
EXPOSE 8000
```
Documentation: "this app listens on 8000". It does **not** open the port. `ports:` in the compose file does that.

```dockerfile
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
```
Docker runs this command inside the container to ask "are you OK?". We use Python because `slim` has no curl.

- `--interval=15s`: check every 15 seconds.
- `--timeout=5s`: no answer in 5 seconds counts as a failure.
- `--start-period=60s`: failures in the first 60 seconds do not count, because loading the ML libraries takes time.
- `--retries=4`: four failures in a row mean `unhealthy`.

Here `127.0.0.1` is correct, because the check runs *inside* the API container.

```dockerfile
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
The command that runs **when a container starts**. `0.0.0.0` means "accept connections from outside this container".
With `127.0.0.1`, the UI container could not connect. The `[...]` form runs Python directly, without a shell in
between, so Python receives the stop signal and can shut down cleanly.

We run one process, because our training worker and its "one run at a time" rule live inside the API process.

## 4. Dockerfile.ui, line by line

```dockerfile
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
```
Exactly the same as the API. This is on purpose: the same steps give the same layers, so Docker builds and stores the
biggest layer once and both images share it. The price: the UI image also holds ML packages it does not use. A
separate, shorter UI requirements file would make it smaller. We can do that later.

There is no `libgomp1`, because the UI never trains a model.

```dockerfile
RUN useradd --create-home --uid 1000 idss
```
The non-root user. There is no workspace folder, because the UI stores no project files. It asks the API for everything.

```dockerfile
COPY .streamlit/config.toml .streamlit/config.toml
COPY data/samples/ data/samples/
COPY ui/ ui/
```
The theme and the 50 MB upload limit, the sample data that **Demo Mode** uploads, and the UI code. We copy
`config.toml` by name, so a local `.streamlit/secrets.toml` can never come along.

```dockerfile
USER idss
EXPOSE 8501
```
Run as the normal user; the app listens on port 8501.

```dockerfile
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=4 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]
```
The same idea as the API. `/_stcore/health` is built into Streamlit.

```dockerfile
CMD ["python", "-m", "streamlit", "run", "ui/app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
```
Start Streamlit. `headless` means "do not try to open a browser": there is none in the container.

## 5. Layer caching

Docker stores the result of each build step as a layer. On the next build it goes from top to bottom:

- nothing changed for this step: use the saved layer (`CACHED` in the output);
- something changed: run this step again, **and every step after it**.

So we put slow things that rarely change first (packages) and fast things that change often last (our code).

| You change | What is rebuilt |
|---|---|
| `api/main.py` | Only `COPY api/` in the API image: seconds |
| `requirements.txt` | The pip install and everything below it: minutes |

What we measured on our laptop: the first build took about 3 minutes. Each image shows 2.23 GB in `docker image ls`, and
1.45 GB of that is the pip layer. Both images share that layer, so the disk holds it only once. Our own code is less
than 1 MB. See it yourself with `docker history idss-api`.

If we wrote `COPY . .` before `pip install`, every small code change would install all packages again.

## 6. Why non-root?

By default, a container runs as root. If an attacker finds a bug in the app, they become root inside the container.
From there it is easier to change the code, install tools, or use a kernel bug to escape to the host.

Our app reads files from users, and **Ask Your Data** runs code written by an LLM (in a sandbox). So we want one more
wall. As `idss`, the process cannot change the app code or install system packages.

Check it:

```powershell
docker compose -f deploy/docker/docker-compose.yml exec api id
```

## 7. Volumes

A container's own files disappear when the container is removed. Our runs, uploads, logs and SQLite database live in
`/app/workspace`, so we put a **named volume** there:

```yaml
volumes:
  - workspace:/app/workspace
```

Docker manages the volume outside the container. Its full name is `idss_workspace` (project name + volume name).

| Command | Containers | Your runs |
|---|---|---|
| `docker compose ... stop` | Stopped | Kept |
| `docker compose ... down` | Removed | Kept |
| `docker compose ... down -v` | Removed | **Deleted** |

Two details:

- When Docker first fills an **empty** named volume, it copies the folder from the image, including its owner. That is
  why we create `/app/workspace` for the `idss` user in the Dockerfile. Without it, we get "Permission denied".
- Only the API has the volume. The UI gets all its data over HTTP.

## 8. Compose networking: why "api" and not "localhost"?

Each container has its own network, with its own `localhost`. **`localhost` always means "this same container".** So
when the UI calls `http://localhost:8000`, it looks for the API inside the UI container. Nothing is there:
"connection refused".

Compose puts both services on one private network (`idss_default`) and runs a small DNS server. Each **service name**
becomes a host name. So `api` gives the address of the API container:

```yaml
environment:
  IDSS_API_URL: http://api:8000
```

| Who is calling | Address of the API |
|---|---|
| UI container | `http://api:8000` |
| Your browser on Windows | `http://localhost:8000` (the published port) |
| The API's own health check | `http://127.0.0.1:8000` |

Your browser does not know the name `api`. That name exists only inside the Docker network.

**Ports.** `"127.0.0.1:8501:8501"` means `host address : host port : container port`. The `127.0.0.1` part allows only
your own machine. IDSS has no login, so we do not want everybody on the Wi-Fi to open it. The UI does not need the
API's published port; we publish it so that we can open `/docs`.

**Start order.** `depends_on` with `condition: service_healthy` starts the UI only after the API's health check passes.
Plain `depends_on` waits only until the container has *started*, not until the app is *ready*.

**Restart.** `restart: unless-stopped` starts a container again after a crash or a Docker restart, but not if you
stopped it yourself. It does **not** restart a container only because it is `unhealthy`.

## 9. Environment variables vs secrets

An **environment variable** is a way to give a setting to a program. A **secret** is a value that hurts you if it
leaks. Some environment variables hold secrets, and some do not:

| Value | Secret? | Where it is |
|---|---|---|
| `IDSS_API_URL` | No | In `docker-compose.yml`, in Git |
| `LOG_LEVEL`, `LLM_PROVIDER` | No | `.env` |
| `LLM_API_KEY`, `TAVILY_API_KEY` | **Yes** | `.env`, never in Git, never in the image |

- **Build time vs run time.** `env_file` is read when the container starts. The image never contains the values.
- **Never** write `ENV LLM_API_KEY=...` or `COPY .env .` in a Dockerfile. Anyone with the image can read it, and
  deleting it in a later layer does not help, because the old layer is still there.
- `.dockerignore` blocks `.env*`, so the file does not even reach the build.
- Only the API gets `.env`. The UI does not need the keys, so it does not have them (least privilege).
- `.env` is optional (`required: false`). Without it, IDSS runs offline without an LLM.

Environment variables are not perfect: anyone who can use Docker on the machine can see them with `docker inspect`, and
`docker compose config` prints them. Do not paste that output in a chat. On AWS, a service such as Secrets Manager or
SSM Parameter Store is the usual place for secrets.

## 10. Common errors and fixes

| You see | Why | Fix |
|---|---|---|
| `failed to connect to the docker API at npipe:...` | Docker Desktop is not running | Start it (`docker desktop start`) and wait until it is ready |
| Docker Desktop stops at once; its log says `engine.sock ... The file cannot be accessed by the system` | An old socket file is left over. **This happened to us** | Quit Docker Desktop, rename the folder `%LOCALAPPDATA%\docker-secrets-engine`, start again. Do not press "Reset to factory defaults": it deletes your images and volumes |
| `port is already allocated` or `bind: ...` | Something else uses 8000 or 8501, maybe `run_all.ps1` | Stop it, or change the **left** port: `"127.0.0.1:8600:8501"` |
| UI says "Backend not running" | The API is down or the URL is wrong | `docker compose ... ps`, then `logs api`; check `IDSS_API_URL` |
| `dependency failed to start: container ... is unhealthy` | The API did not become healthy | `docker compose ... logs api` |
| `"/requirements.txt": not found` during a build | Wrong build context | Run from the project root, with the final `.` |
| `libgomp.so.1: cannot open shared object file` | LightGBM's Linux library is missing | Keep the `libgomp1` line |
| `Permission denied: '/app/workspace/...'` | The volume belongs to root | Check that `install -d -o idss` is in the Dockerfile; an old volume keeps its old owner |
| You changed code but see the old app | The image is a copy of the old code | `up --build -d` |
| You changed `.env` but nothing happens | It is read only when a container is created | `up -d` again; `restart` is not enough |
| Ollama on your PC is not reachable | `localhost` is the container itself | `LLM_BASE_URL=http://host.docker.internal:11434/v1` in `.env` |
| "Open PDF" links in the **All reports** table do not open | They use `http://api:8000`, which your browser does not know | Use the **Download** buttons, or replace `api` with `localhost` in the address |
| Exit code 137 | The container was killed, often because memory ran out | Close other apps, or give WSL 2 more memory |

## 11. Cheat sheet: 10 commands

Run these from the project root. `up` and `down` are safe for your runs; number 10 deletes them.

| # | Command | What it does |
|---|---|---|
| 1 | `docker compose -f deploy/docker/docker-compose.yml up --build -d` | Build and start everything in the background |
| 2 | `docker compose -f deploy/docker/docker-compose.yml ps` | Status and health |
| 3 | `docker compose -f deploy/docker/docker-compose.yml logs -f api` | Follow the API logs (Ctrl+C stops following, not the app) |
| 4 | `docker compose -f deploy/docker/docker-compose.yml exec api bash` | Open a shell in the API container |
| 5 | `docker compose -f deploy/docker/docker-compose.yml stop` | Stop; keep containers and data |
| 6 | `docker compose -f deploy/docker/docker-compose.yml down` | Remove the containers; keep the data |
| 7 | `docker image ls` | List images and their sizes |
| 8 | `docker history idss-api` | Show the layers of an image |
| 9 | `docker volume ls` | List volumes |
| 10 | `docker compose -f deploy/docker/docker-compose.yml down -v` | Remove the containers **and delete all runs** |

Practice: [15 interview questions about this setup](01-docker-interview.md).
