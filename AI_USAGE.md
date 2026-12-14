# AI tool use

> Draft: edit this into your own words before submitting.

- **Claude Code (Claude Opus 5.5)** scaffolded the repo: folder layout, config files, the dialogue state machine, the rules NLU, the Hindi number/date parsers, the harness and the starter and extra scenarios.
- _Add: which parts you wrote or rewrote yourself, and any other tools you used._

## One thing a tool got wrong, and how it was found

The agent's policy guard (`calling-runtime/runtime/call/policy.py`) checked replies for threat words with a regex containing `FIR`, without word boundaries and case-insensitive. It matched "**fir**st" in the English line *"…but first I need to verify your identity"*, so the guard would have replaced a harmless line with a different one. A unit test that runs every pre-verification template through the guard (`tests/test_policy.py`) caught it. The fix was to wrap the word list in `\b…\b`.

A second example: the first version of the third-party flow ended the call as soon as Rohit's wife said he was at the office, without asking when he could be reached (rule 2). The scenario still passed, because the outcome JSON was right. It was only found by reading the transcript in `results.md`, which is why the report includes full transcripts.
