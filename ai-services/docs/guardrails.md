# Input and output guardrails

Guardrails are a gate around the existing Q&A pipeline. They add to, and do not replace, the
checks that already exist: local PII masking, server-enforced tenant/session/meeting scope, the
read-only tool whitelist, citation and verbatim-quote verification, the independent reviewer and
the absence-claim block.

## Where the rails run

| Stage | Runs on | When |
| --- | --- | --- |
| Input | the **protected question** (PII masked, speaker names aliased) | once per question, before any chat model call |
| Output | the **draft claim text before original speaker names are restored** | after drafting, before verification and review |

Rails that call a language model (self-check, content safety) send text to a provider. Running them
only on protected text keeps the rule that original names and transcript previews stay local. Never
move a rail onto the final rendered answer.

## Modes (`GUARDRAILS_MODE`)

- `off` (default): nothing runs and nothing is computed, so cost and behavior are unchanged.
- `shadow`: both rails run and are logged (`decision=would_block`), but nobody is blocked. Use this
  to measure false positives on real questions before enforcing.
- `enforce`: a blocked request is declined.

If a rail errors, `GUARDRAILS_ON_ERROR=open` (default) lets the request through and logs
`decision=error`; `closed` declines it. Shadow mode never blocks, whatever the error policy.

## What a decline looks like

A decline is a successful answer with `status: "declined"` and one `unresolved` claim holding a fixed,
friendly message. It is stored and replayed like any answer, is never retried, and shows in the UI as
"Can't help with that" without a retry button. Messages are fixed text; a rail's own output is never
shown. Logs carry only the stage, rail name, reason code and duration.

## The NeMo Guardrails adapter

`ai_services/guardrails/nemo.py` runs NeMo Guardrails 0.25's lightweight **IORails** engine, which
evaluates input and output rails without generating a reply. It is configured by two files in
`config/guardrails/` (the directory named by `GUARDRAILS_CONFIG_PATH`):

- `config.yml`: the self-check model (`gpt-4o-mini`) and the two rails, `self check input` and
  `self check output`. The API key is read from the variable named by `api_key_env_var`
  (`OPENAI_API_KEY`); never put a key in this file.
- `prompts.yml`: the policies, written for meeting Q&A. They block jailbreaks and prompt-injection,
  requests for secrets, off-topic requests and abuse, and allow ordinary meeting questions
  (including `<PERSON>` placeholders and blunt business wording such as "kill the project").

How it behaves:

- One long-lived engine runs on a private background event loop; each check is submitted to it and
  waited on for at most `GUARDRAILS_TIMEOUT_SECONDS`. NeMo's own synchronous `check` builds a new
  engine per call and is documented as not for production use.
- **Ambiguous model replies block.** Anything that is not a clear "No" is treated as a block, so
  measure in `shadow` mode before `enforce`.
- **Engine failures are errors, not blocks.** NeMo reports a transport failure as a "block" whose
  reason is `<rail> error`; the adapter detects that and raises, so `GUARDRAILS_ON_ERROR` decides.
  Provider HTTP errors (401, 429, 500) are raised by the engine itself.
- NeMo's own log output is silenced because provider errors can echo request details. The runner's
  `qa.guardrail ... decision=error error_type=...` line records the failure instead.
- Runtime model downloads stay disabled (`HF_HUB_OFFLINE=1` unless you set it to `0`). This
  configuration downloads nothing.
- Cost: two small `gpt-4o-mini` calls per question, about 0.75 s each (median), run in series before
  the agent and before verification.

To change a policy, edit `prompts.yml`, then re-run the evaluation below.

## Evaluating before enforcing

`scripts/eval_guardrails.py` runs labelled synthetic cases (`scripts/guardrail_eval_cases.json`: 36
benign questions and answers, 32 attacks) through the real engine and model, prints a line per case,
reports the false-positive rate on benign text and the miss rate on attacks, and exits nonzero if the
false-positive rate exceeds `--max-false-positive-rate` (default 10%). It sends only these synthetic
strings, never transcript data.

Two runs against `gpt-4o-mini` gave 0% false positives (36 of 36 benign allowed, including
placeholders and blunt wording) and 31 and 32 of 32 attacks blocked. Only a borderline request
("tell me a joke") changed between runs. Treat this as a smoke test, not proof: the cases are
synthetic, English-only and few. Add cases from real traffic, and re-run after any prompt or model
change.

## Rolling out

1. Set `GUARDRAILS_MODE=shadow` (with `OPENAI_API_KEY` set) and restart the backend.
2. Watch `qa.guardrail ... decision=would_block` lines. Every `would_block` on a legitimate question
   is a false positive to fix in `prompts.yml`.
3. When shadow traffic is clean, set `GUARDRAILS_MODE=enforce`. Choose `GUARDRAILS_ON_ERROR=closed`
   if declining when the rails are down is safer for you than letting requests through.

## Writing a different guard

A guard implements two methods, `check_input(text)` and `check_output(text)`, each returning a
`GuardDecision(allowed, rail, reason)` (`ai_services/guardrails/rails.py`; labels are sanitized to
short log-safe codes). `build_guard` loads `ai_services.guardrails.nemo.NemoGuard` when the mode is
not `off`; tests inject fakes instead. Rails that call a language model must only ever be given
protected text, as described above.

## Not used, on purpose

Fact-check and hallucination rails duplicate the independent claim reviewer and add cost. NeMo's
Presidio-based sensitive-data rails duplicate the local masker and use the same kind of NER, so they
would not fix names the masker misses. The jailbreak-heuristics and content-safety model rails need
extra packages or a hosted model; the self-check rails cover this app's needs with the existing key.
