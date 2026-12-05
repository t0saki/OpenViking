# Real-agent Windows smoke (dev tooling)

Installs a real agent CLI on a `windows-2025` runner, installs the OpenViking
plugin into it with the real launcher (`install.ps1 --yes --harness <id>`),
runs one headless turn with a Chinese prompt against a mock model, and checks
from a mock OpenViking's request log that the hooks really ran. No credentials:
the agent gets a dummy key and a model URL on 127.0.0.1.

| File | What it is |
| --- | --- |
| `run-host.mjs <host>` | the driver |
| `cases/<host>.mjs` | one host: how to install it, point it at the mock, run a turn, what to expect |
| `hosts.json` | the hosts the workflow runs, and per host the git modes and PowerShells |
| `mock-openviking.mjs` | mock server for every route the plugin calls; logs each request |
| `mock-model.mjs` | Anthropic Messages, OpenAI Responses and Chat Completions (SSE when asked); logs each request |
| `hook-probe.cjs` | loaded through `NODE_OPTIONS` to log which process started each hook (observation only) |
| `plan-matrix.mjs` | the workflow's matrix from `hosts.json` |

## Running one host

On the runner: push to `dev/windows-smoke-<host>` (only that host) or to
`dev/windows-smoke` (all of `hosts.json`). The workflow is
`.github/workflows/dev-windows-smoke.yml`; every job uploads
`ovsmoke-<host>-git-<mode>-ps-<ver>` with the logs below.

Locally (Linux works for most of it; the launcher runs under `pwsh` when one is
found or named in `OVSMOKE_PWSH`, else the engine runs directly):

```sh
node examples/memory-plugin-shared/sync.mjs
OVSMOKE_ROOT=/tmp/ovsmoke node .github/scripts/windows-smoke/run-host.mjs claude-code
```

Staging the plugin bundle needs bash (Git Bash on Windows; the workflow stages
it before hiding Git). `OPENVIKING_TEST_BUNDLE_DIR` reuses a staged bundle.

## What the driver does and checks

1. Starts both mocks and a download site serving `installer.zip` and the
   staged plugin release (as `installer/launcher.test.mjs` does).
2. `case.install(ctx)`, then `case.configure(ctx)`. The profile is
   `<root>/Jane O'Doe 张三` (`USERPROFILE`, `HOME`, `APPDATA`, `LOCALAPPDATA`);
   the turn runs in `<profile>/项目 work`.
3. The launcher with `--yes --harness <case.harness> --url <mock> --api-key <dummy>`
   plus `case.installArgs`: must exit 0 with nothing "Not done".
4. `case.turn(ctx)` with `OPENVIKING_DEBUG_LOG` and the hook probe on, then
   waits up to 45 s for the expected requests (writes may come from a
   detached worker). Checks: exit code (`expect.exitCode`, default 0); the
   model's reply in the output (`expect.replyInOutput`, default on); the agent
   called the mock on `case.wire`; the prompt reached the model; every
   `expect.events` entry matched in the OpenViking log, and for
   `containsPrompt` / `containsReply` the Chinese text is intact in its body;
   every request's User-Agent matches `expect.userAgent` and carries the key;
   with `expect.recallReachesModel`, the recalled memory reached the model; no
   hook error (`case.hookErrors(ctx, turn)` plus errors in the hook debug log);
   with `expect.hookParent(ctx)`, every hook process was started by a process
   whose image name matches.
5. The launcher with `--uninstall`, then `case.uninstall(ctx)`; another turn
   must still exit as expected and send nothing to OpenViking.

## Writing a case

`cases/<host>.mjs` default-exports:

```js
export default {
  id: "my-host",
  harness: "my-host",            // the installer's --harness id
  wire: "anthropic" | "responses" | "chat",
  installArgs: [],               // extra launcher flags
  async install(ctx) { return { ok, version, detail } },   // install the CLI, ctx.addPath(...)
  async configure(ctx) { ctx.setEnv({ ... }) },            // point it at ctx.modelUrl, no login
  turn(ctx) { return { file, args, env?, cwd?, stdin?, timeoutMs? } },  // one headless turn with ctx.prompt
  expect: {
    events: [{ name, method, path: /regex/, query?: /regex/, containsPrompt?, containsReply? }],
    userAgent: /^openviking-memory-<client>\//u,
    recallReachesModel: true,
    hookParent(ctx) { return /^(powershell|pwsh)\.exe$/iu },   // or null to only record
    exitCode: 0,
  },
  hookErrors(ctx, turn) { return [] },  // the host's own way of showing a hook failure
  observe(ctx, data) {},                // extra notes for the report (ctx.note)
  async uninstall(ctx) {},              // what the installer leaves to the host's CLI
  writtenFiles(ctx) { return { label: path } },   // copied after install and after uninstall
  collectLogs(ctx) {},                  // the host's own logs (ctx.collect(path, label))
};
```

`ctx` has `root`, `profile`, `workdir`, `toolsDir`, `artifacts`, `env`,
`setEnv`, `addPath`, `modelUrl` (no `/v1`), `ovUrl`, `prompt`, `promptCjk`,
`replyText`, `run(file, args, opts)`, `which`, `collect`, `note`, `check`,
`isWindows`. Then add the host to `hosts.json` (`git`, `powershell` lists).

## Logs (artifact / `OVSMOKE_ARTIFACTS`)

`report.json` (every check and observation, also in the job summary),
`console.log` (every command the driver ran, with output),
`openviking-requests.jsonl`, `model-requests.jsonl`, `hook-debug.jsonl` (the
plugin's own debug log), `hook-probe.jsonl` (each hook process: parent image,
argv, cwd, shell hints), `turn*.stdout.txt` / `.stderr.txt`, and
`files/after-install/…`, `files/after-uninstall/…` (configs the install wrote),
plus whatever the case collects.
