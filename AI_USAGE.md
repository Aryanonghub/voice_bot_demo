# AI tool use

I used **Claude Code (Claude Opus 5.5)** as my main coding tool. Commits it helped write carry a `Co-Authored-By` line.

- **What I decided:** the architecture (keyword rules first, then the LLM under a 3 s deadline, with the rules checking the LLM's numbers), approved fixed lines instead of free LLM replies, the filler/holding-line approach to dead air, Smart Turn for end of turn, the vendor choices and the assumptions in the README.
- **What Claude Code wrote, with me reviewing and steering:** most of the code: the dialogue state machine, the Hindi number and date parsers, the voice session, the harness, the report generator and the first drafts of the scenarios and README.
- **How I checked it:** I read the transcripts, not just PASS/FAIL. I ran the audio scenarios and listened to the recorded WAVs. I kept a holdout set of generated scenarios that I didn't fix against, to see whether the agent was being overfitted to the starter scenarios.
- **LLMs inside the project** (OpenAI, Groq and Gemini, for understanding the caller, the LLM judge and the scenario generator) are part of the system, not development tools. They're described in the README.

## One thing a tool got wrong, and how I found it

Claude Code wrote the agent's policy guard (`calling-runtime/runtime/call/policy.py`) with a case-insensitive threat-word regex containing `FIR` and no word boundaries. It matched "**fir**st" in the harmless English line *"…but first I need to verify your identity"*, so the guard would have swapped a correct line for a different one. I caught it with a unit test that runs every pre-verification line through the guard (`tests/test_policy.py`). The fix was to wrap the word list in `\b…\b`.

A second one: the first version of the third-party flow ended the call as soon as Rohit's wife said he was at the office, without asking when he could be reached (rule 2). The scenario still **passed**, because the outcome JSON was correct. I only noticed it by reading the transcript. That's why `results.md` now includes full transcripts, and why I don't treat a PASS as proof the call went well.
