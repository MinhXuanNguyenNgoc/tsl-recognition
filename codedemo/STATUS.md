# Status

This file is the live coordination board for humans and AI agents working on
multiple machines against the same GitHub-backed codebase.

## Start Here

Before starting work:

1. Run `git pull --rebase`.
2. Check the current branch with `git branch --show-current`.
3. Read the `Active` section below.
4. Claim or update the task you are about to work on.
5. Avoid editing files already owned by another active task unless necessary.

Before stopping work:

1. Update your task entry below.
2. Record blockers and the exact next step.
3. Commit and push if another machine may continue the task.

## Active

- Task: fix holistic-demo startup with shared holistic-live app
  Owner: codex
  Branch: rectangle
  Scope: `tools/holistic_demo.py`, `web/holistic-demo/index.html`
  State: done
  Updated: 2026-05-28 Asia/Taipei
  Next step: restart `tools/holistic_demo.py`, reload the demo page, and verify the model reaches Loaded before starting the camera

- Task: show holistic-live recognizer troubleshooting details
  Owner: codex
  Branch: rectangle
  Scope: `web/holistic-live/index.html`, `web/holistic-live/app.js`, `web/holistic-live/styles.css`
  State: done
  Updated: 2026-05-28 Asia/Taipei
  Next step: test live signing and watch Request, Window, Decoder, Gloss, and Error fields while recognition runs

- Task: fit holistic-live status and camera in first viewport
  Owner: codex
  Branch: rectangle
  Scope: `web/holistic-live/index.html`, `web/holistic-live/styles.css`
  State: done
  Updated: 2026-05-28 Asia/Taipei
  Next step: run the dev page at the demo display resolution and fine-tune compact spacing if needed

- Task: show holistic-live backend debug config
  Owner: codex
  Branch: rectangle
  Scope: `tools/holistic_live_dev_server.py`, `web/holistic-live/`
  State: done
  Updated: 2026-05-28 Asia/Taipei
  Next step: start `tools/holistic_live_dev_server.py` and verify the Backend Debug card shows the server process environment

- Task: review architecture truth and write COMPUTEX demo guide
  Owner: codex
  Branch: rectangle
  Scope: `ARCHITECTURE.md`, `DEMO_GUIDE_528.md`
  State: done
  Updated: 2026-05-28 Asia/Taipei
  Next step: review `DEMO_GUIDE_528.md` and adjust wording for the final COMPUTEX talk track if needed

- Task: close real model backend path
  Owner: unassigned
  Branch: rectangle
  Scope: `training/`, `server/`, `tools/holistic_live_dev_server.py`
  State: ready
  Updated: 2026-05-21 Asia/Taipei
  Next step: collect real `web/holistic-live` exports, label them, train one artifact, validate it, and run backend in `HOLISTIC_RECOGNIZER_MODE=model`

- Task: continue `holistic-live` UX refinements
  Owner: codex
  Branch: rectangle
  Scope: `web/holistic-live/`, `training/config.py`, `TRAIN.md`
  State: done
  Updated: 2026-05-27 Asia/Taipei
  Next step: use the new 8-second capture settings for phrase collection; tune again only if real camera FPS is much lower than expected

- Task: keep tech talk documents synchronized
  Owner: codex
  Branch: rectangle
  Scope: `SPEECH.md`, `SPEECH_TW.md`, `AGENTS.md`
  State: done
  Updated: 2026-05-27 Asia/Taipei
  Next step: when either speech file changes materially, update the other in the same work session

## Blockers

- No blessed trained export is checked into the repo.
- Deployment to another machine still requires local runtime assets:
  `mediapipe/models/holistic_landmarker.task` and the trained model bundle.

## Recent Decisions

- The visible transcript dialog was intentionally replaced by a compact top-right
  result overlay.
- `Export Window`, `Export Session`, and `Clear Session` were restored to the
  top control bar.
- The old transcript state DOM is still present in hidden support markup because
  `web/holistic-live/app.js` still depends on it.
- Training scripts should be run with `py -3.11 -m ...`, not by direct file path.

## Current Recommended Priority

1. Produce one trained export from real captures.
2. Validate the artifact with `server/tools/validate_model_artifact.py`.
3. Run the backend in `model` mode and verify end-to-end requests from
   `web/holistic-live`.
4. Only after that, mark the open model-service task complete in `TASK.md`.
