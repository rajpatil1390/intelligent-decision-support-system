# Docker interview questions, based on our setup

Try to answer before you read the answer. Details: [01-docker.md](01-docker.md).

**1. What is the difference between a container and a virtual machine?**
A VM has its own operating system and kernel. A container is an isolated process that shares the host's kernel, so it is
lighter and starts faster, but the isolation is weaker. On our Windows laptops, Docker Desktop runs Linux containers
inside one WSL 2 VM.

**2. What is the difference between an image and a container?**
An image is a read-only package; a container is a running or stopped copy of it. We have two images, `idss-api` and
`idss-ui`, and Compose starts one container from each.

**3. Why do you copy `requirements.txt` before the code?**
For layer caching. Docker reruns a changed step and every step after it. Our code changes often and our packages
rarely, so a code change does not reinstall all packages.

**4. Why `python:3.12-slim` and not the full image or Alpine?**
Slim is much smaller than the full image and has fewer packages to patch. Alpine uses musl instead of glibc, and some
Python ML packages have no ready-made musl wheels, so they can need long builds. With slim we add only one system
package, `libgomp1` for LightGBM.

**5. Why do your containers run as a non-root user?**
If someone breaks into the app, they get a user with few rights, not root. Our `idss` user can write to
`/app/workspace` but cannot change the code. This matters because we accept uploads and run sandboxed LLM code.

**6. Why does the UI call `http://api:8000` and not `http://localhost:8000`?**
Inside a container, `localhost` is that same container. Compose puts both services on one network and its DNS turns the
service name `api` into the API container's address.

**7. What is the difference between `EXPOSE` and `ports`?**
`EXPOSE` is documentation in the image. `ports` in Compose really publishes the port on the host. We publish on
`127.0.0.1`, so only our own machine can open the app, because IDSS has no login.

**8. Why does Uvicorn listen on `0.0.0.0` in the container? Is that not unsafe?**
With `127.0.0.1`, it would accept connections only from inside its own container, and the UI could not reach it.
`0.0.0.0` applies inside the container; who can reach it from outside is decided by the published port, which we bind to
the host's `127.0.0.1`.

**9. Where is your data, and what happens after `docker compose down`?**
In the named volume `idss_workspace`, mounted at `/app/workspace`: runs, uploads, logs and SQLite. `down` removes the
containers but keeps the volume. `down -v` deletes the volume too.

**10. How do you handle API keys?**
They are in `.env`, which is in `.gitignore` and `.dockerignore`. Compose passes them to the API container at start
(`env_file`), so they are not in the image. The UI does not get them. On AWS we would use a secrets service.

**11. Why is `ENV LLM_API_KEY=...` in a Dockerfile a bad idea?**
The value becomes part of the image, and anyone who can pull the image can read it with `docker history` or
`docker inspect`. Removing it in a later layer does not remove it from the earlier one.

**12. What does your health check do, and who uses it?**
It calls `/health` with Python, because slim has no curl. Compose uses it: the UI has `depends_on` with
`condition: service_healthy`, so it starts only when the API is ready. Docker alone does not restart an unhealthy
container; our restart policy reacts when the process exits.

**13. What is the difference between `RUN` and `CMD`?**
`RUN` runs while the image is built and saves the result as a layer, for example `pip install`. `CMD` is the default
command when a container starts, for example Uvicorn. We write `CMD` as a JSON list, so the app gets the stop signal
directly and not through a shell.

**14. What is `.dockerignore` for?**
It keeps files out of the build context. That makes builds faster and protects secrets. Ours excludes `.env*`, `.git`,
`.venv`, `tests`, `docs` and `workspace`.

**15. Could you run three copies of the API container to handle more users?**
Not safely today. The training worker and its one-run-at-a-time rule live in the API process, and the data is in SQLite
and local files on one volume. First we would move the database to something like PostgreSQL, the files to S3, and the
training jobs to a queue with separate workers. The UI also keeps session state, so several UI copies need sticky
sessions.
