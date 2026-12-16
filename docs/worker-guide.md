# Helping analyse positions: worker guide

This guide shows how to let your computer, or a rented cloud computer, analyse Double Fischer Random starting positions for this project. No programming knowledge is needed. You copy a few commands and click through a few web pages.

> **Status (2026-12-16):** written before the first real worker run. Steps marked *(not yet tested)* have not been checked end to end. Cloud provider screens change often, so menu names may look slightly different.
>
> **Who can take part right now:** people the maintainer has invited to the GitHub repository. An open version for everyone (one command, login in the browser, no token) is planned.

## What happens when you run a worker

1. The worker asks GitHub which batch ("chunk") of positions nobody is working on yet, and reserves it.
2. It runs the chess engine Stockfish on those positions. One chunk takes about 20–60 minutes, depending on your computer.
3. It uploads the results to GitHub as a pull request. GitHub checks them automatically and adds them to the project.
4. It takes the next chunk, until nothing is left or you stop it.

You can stop it at any time. At most the chunk in progress is lost, and it is handed to someone else after about an hour. Starting it again continues with a new chunk.

Your computer will be busy: the worker uses all processor cores at full load. Fans get loud and a laptop gets warm. Keep laptops plugged in.

## Before you start

You need three things.

### 1. A GitHub account and an invitation

- Create a free account at [github.com](https://github.com) if you do not have one.
- Send your GitHub user name to the maintainer and accept the invitation e-mail ("You've been invited to collaborate on ...").

### 2. A token (a password just for the worker)

The token lets the worker reserve chunks and upload results, and nothing else.

1. On GitHub, click your profile picture (top right) → **Settings**.
2. In the left menu, at the very bottom: **Developer settings** → **Personal access tokens** → **Fine-grained tokens** → **Generate new token**.
3. Fill in:
   - **Token name:** `dfrc-worker`
   - **Expiration:** 30 or 90 days
   - **Resource owner:** the owner of the repository (the maintainer's account or organisation)
   - **Repository access:** *Only select repositories* → `double-fischer-random`
   - **Permissions → Repository permissions:** set **Contents** to *Read and write* and **Pull requests** to *Read and write*. Leave everything else at *No access*.
4. Click **Generate token** and copy the token (it starts with `github_pat_`). GitHub shows it only once. Store it somewhere safe, for example in a password manager.

Treat the token like a password: do not post it in chats, screenshots or issues. If it leaks, delete it on the same page and create a new one.

> If GitHub does not offer the repository under *Resource owner*, the repository belongs to someone else's personal account. Ask the maintainer; the fix is either a classic token or moving the repository to a GitHub organisation.

### 3. The run name

The maintainer tells you which run to work on, for example `s2-small-all`.

In all commands below, replace:

| Placeholder | Replace with |
|---|---|
| `YOUR_TOKEN` | your token (`github_pat_...`) |
| `RUN_NAME` | the run name, e.g. `s2-small-all` |
| `OWNER` | the GitHub owner of the repository, e.g. the maintainer's user name |

## Option A: your own computer with Docker (recommended)

Docker runs the worker in a sealed box with everything it needs, including the right Stockfish version. *(not yet tested)*

1. **Install Docker Desktop** from [docker.com](https://www.docker.com/products/docker-desktop/) (Mac, Windows) or Docker Engine (Linux). Start it once and wait until it says it is running.
2. **Open a terminal:**
   - Mac: press `Cmd + Space`, type `Terminal`, press Enter.
   - Windows: press the Windows key, type `PowerShell`, press Enter.
   - Linux: your usual terminal.
3. **Start the worker** by pasting this (one line on Windows PowerShell: replace each `\` line break with a space):

   ```sh
   docker run --rm --pull always \
     -e GITHUB_TOKEN=YOUR_TOKEN \
     -e RUN=RUN_NAME \
     ghcr.io/OWNER/dfrc-worker
   ```

   The first start downloads the worker (a few hundred MB). Then you see log lines like `chunk 0012: claimed` and a progress bar.
4. **Stop it** with `Ctrl + C` in the same window. Start it again with the same command.

Optional settings (add them as extra `-e` lines before the last line):

| Setting | Meaning | Example |
|---|---|---|
| `THREADS` | how many processor cores to use (default: all) | `-e THREADS=6` leaves some cores free for you |
| `HASH_MB` | engine memory in MB (default 2048) | `-e HASH_MB=1024` on computers with little RAM |

**Keep the computer awake.** If the computer sleeps, the worker pauses.

- Mac: System Settings → Lock Screen → set "Turn display off" to whatever you like, and in Battery/Energy settings enable "Prevent automatic sleeping when the display is off" (on power adapter). You can turn off the screens with `Ctrl + Shift + Power`; the worker keeps running. Do not close the lid unless an external monitor is connected.
- Windows: Settings → System → Power → set "When plugged in, put my device to sleep after" to *Never*.

## Option B: your own computer without Docker

For people who prefer not to install Docker. *(not yet tested)*

1. **Install uv** (a small Python tool):
   - Mac/Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. **Install Stockfish 19** and make sure the command `stockfish` works in the terminal:
   - Mac: `brew install stockfish` (needs [Homebrew](https://brew.sh)).
   - Windows/Linux: download Stockfish 19 from [stockfishchess.org](https://stockfishchess.org/download/) and put the program somewhere on your PATH, renamed to `stockfish`.
   - Check with `stockfish` → it should print `Stockfish 19 ...`; type `quit` to leave.
   Results are only accepted from the same Stockfish version as the rest of the run.
3. **Download the project:** `git clone https://github.com/OWNER/double-fischer-random.git` and `cd double-fischer-random` (or download the ZIP from the GitHub page and open a terminal in that folder).
4. **Start the worker:**

   ```sh
   GITHUB_TOKEN=YOUR_TOKEN REPO=OWNER/double-fischer-random uv run poe run-work RUN_NAME
   ```

   On Windows PowerShell: `$env:GITHUB_TOKEN="YOUR_TOKEN"; $env:REPO="OWNER/double-fischer-random"; uv run poe run-work RUN_NAME`

## Option C: a computer in the cloud

A cloud computer ("virtual machine", VM) works while yours is off. The steps are the same everywhere: create a Linux VM, connect to it, install Docker, start the worker, and delete the VM when you are done.

**Before anything else, set a budget limit.** Every provider lets you set a spending alert or limit. Do this first so a forgotten VM cannot surprise you.

### Which machine?

| Choose | Why |
|---|---|
| Linux, Ubuntu 24.04 | the commands below assume it |
| "compute-optimized" or "dedicated vCPU" type, as many cores as your budget allows | Stockfish needs constant full CPU; small "burstable"/"shared" free-tier machines (e2-micro, t3.micro, B1s) are too slow to be useful |
| 2 GB RAM per core is plenty | the worker needs little memory |
| "Spot" / "preemptible" if offered | much cheaper; if the provider stops the VM, only the current chunk is lost |

### Common steps on the VM

After the provider-specific part below, you are connected to the VM in a terminal (a black window with a prompt like `ubuntu@...$`). Then paste:

```sh
curl -fsSL https://get.docker.com | sudo sh
sudo docker run -d --restart unless-stopped --name dfrc-worker \
  -e GITHUB_TOKEN=YOUR_TOKEN -e RUN=RUN_NAME ghcr.io/OWNER/dfrc-worker
```

- `-d` runs it in the background, so you can close the window; `--restart unless-stopped` restarts it after a reboot of the VM.
- Watch it: `sudo docker logs -f dfrc-worker` (leave with `Ctrl + C`; the worker keeps running).
- Stop it: `sudo docker stop dfrc-worker && sudo docker rm dfrc-worker`.

When the worker has nothing left to do, it exits. **Then delete the VM** in the provider's console (not just stop it: stopped VMs can still cost money for their disk).

### Oracle Cloud (Always Free) *(not yet tested)*

Oracle's free tier includes an Arm VM with 4 cores and 24 GB RAM that stays free permanently. It is about a third as fast as a modern laptop but costs nothing. Free capacity is often sold out; try another region or try again later.

1. Sign up at [oracle.com/cloud/free](https://www.oracle.com/cloud/free/) (a credit card is needed for verification; Always Free resources are not charged).
2. Console → **Compute** → **Instances** → **Create instance**.
3. **Image and shape** → **Change shape** → **Ampere** → `VM.Standard.A1.Flex`, 4 OCPUs, 24 GB memory. Image: Ubuntu 24.04.
4. **Add SSH keys:** choose "Generate a key pair for me" and download the private key.
5. Create, wait until it is *Running*, copy the **Public IP address**.
6. Connect from your terminal: `ssh -i path/to/downloaded-key ubuntu@PUBLIC_IP` (on Mac/Linux first `chmod 600 path/to/downloaded-key`).
7. Run the common steps above. This is an Arm machine; the same image works, because it is built for both Arm and Intel/AMD.

### Google Cloud (free trial credit) *(not yet tested)*

New accounts usually get trial credit for 90 days; trial accounts are limited to a few cores at a time.

1. Sign up at [cloud.google.com](https://cloud.google.com) and create a project.
2. **Billing** → **Budgets & alerts** → create a budget (for example 10 €) with e-mail alerts.
3. **Compute Engine** → **VM instances** → **Create instance**.
   - Machine: series **C3** or **C2D** (compute-optimized), as many vCPUs as your quota allows (often 8 on trial accounts).
   - **VM provisioning model:** *Spot*.
   - Boot disk: Ubuntu 24.04, 10 GB.
4. Create, then click **SSH** next to the instance; a terminal opens in the browser.
5. Run the common steps above.

### Hetzner Cloud (paid, simple) *(not yet tested)*

Not free, but simple and cheap, billed by the hour.

1. Sign up at [hetzner.com/cloud](https://www.hetzner.com/cloud).
2. Create a project → **Add Server**.
   - Location: any.
   - Image: Ubuntu 24.04.
   - Type: **Dedicated vCPU** (CCX line), for example 8 or 16 vCPUs. Shared types also work but are slower per core.
   - SSH key: add your public key, or let Hetzner e-mail you a root password.
3. Create, copy the IP, connect with `ssh root@IP` (no `sudo` needed below if you are root).
4. Run the common steps above.
5. Afterwards: **Delete** the server (Hetzner bills existing servers even when they are switched off).

## Is it working?

- The log shows `claimed chunk ...`, a progress bar, and after each chunk `published chunk ... PR #...`.
- On GitHub, the repository's **Pull requests** tab shows a PR named `results: RUN_NAME chunk NNNN` per finished chunk. A green check means it was accepted and merged.

## Common problems

| Message or symptom | Cause | Fix |
|---|---|---|
| `401` or `Bad credentials` | token wrong or expired | create a new token, check you copied all of it |
| `403` or `Resource not accessible` | token lacks a permission or the repository | recreate the token with Contents and Pull requests *Read and write* for this repository |
| `404` for the run | run name misspelled | check `RUN_NAME` with the maintainer |
| `Cannot connect to the Docker daemon` | Docker is not running | start Docker Desktop (or `sudo systemctl start docker` on Linux) |
| `exec format error` | processor type the image isn't built for (only Intel/AMD and Arm 64-bit are supported) | use an Intel/AMD or Arm 64-bit machine |
| worker exits immediately with "no open chunks" | the run is finished or all chunks are reserved | nothing to do; ask for the next run |
| computer very slow | worker uses all cores | stop it, start again with `-e THREADS=...` set lower |
| PR shows a red cross | the results failed the automatic check | nothing to do on your side; the maintainer looks into it |
