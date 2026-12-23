# Records of the three LLM searches (thesis, Chapter 10)

Everything the searches sent, received and scored. The files are unchanged from the original archive, `llm_search_records.zip` (SHA-256 `fec172448608d46aa12fff662789b69b9c74691a5f582e311273da3de1baf613`).

```
search/S<s>/g<g>_o<k>_prompt.txt   prompt of search s, generation g, offspring k
search/S<s>/g<g>_o<k>_reply.txt    the reply, as received
search/S<s>/g<g>_o<k>.py           the code taken from the reply, as scored
search/S<s>/g<g>_o<k>_meta.json    operator and parents
search/S<s>/state.json             all 25 designs of the search with their scores on the four scenes
search/seed.py, seed.json          the seed design (Baseline MRG) and its scores
designs/baseline_mrg.py            the same seed design
SHA256SUMS                         checksum of every file above
```

LLM-S1 is `S1/g6_o3.py`, LLM-MRG is `S2/g6_o3.py` and LLM-S3 is `S3/g6_o4.py`.

## How the replies were made

| | |
|---|---|
| Model | Claude Opus 5.5 (Anthropic), as recorded in the methodology draft of the same day |
| Exact model ID or snapshot | not logged; the files don't name a model |
| Access | agents started from a Claude chat session, one new agent per prompt. Not direct API calls |
| Instruction to each agent | read the prompt file, write one reply file, do nothing else, don't run the code |
| Temperature and other sampling settings | not set and not logged |
| System prompt of the agent | supplied by the platform, not logged |
| Date | 13 December 2026, file times 01:56 to 12:30 (clock of the workspace) |
| Size | 72 prompts, 896,861 characters; 72 replies, 309,138 characters |
| Tokens and cost | not logged. The run counted against the usage limit of the chat platform |

- The agents had file tools. They were *told* to use only the prompt. Nothing technical stopped them from opening other files, and there is no log of their tool calls here.
- Generation 4 was launched twice. A usage limit stopped the first launch, and the same 12 prompts were sent again after the limit was reset. The archived replies are from the second launch. No generation 4 design had been scored before it.

## Checking the records

```bash
python records/llm_search/verify.py                              # NumPy only
python records/llm_search/verify.py --rescore indian_pines       # needs the package and the scene
```

The first command checks the checksums, that each scored design is the code in its reply, that each prompt holds the parents it should, that the seeded parent draws and the survivors repeat, and that LLM-MRG is the best design. It can't show which model wrote the replies.

The second runs the archived designs again. No LLM is needed. Results in December 2026, for 73 designs (72 generated and the seed):

| Scene | Same fitness to 4 decimals | Largest difference |
|---|---|---|
| Indian Pines | 67 | 0.96 |
| Pavia University | 68 | 0.44 |
| Salinas Valley | 69 | 0.03 |

The best design of each search has the same fitness on all three scenes. Botswana wasn't available. The cause of the remaining differences hasn't been traced.

## When the model is withdrawn

The reported designs are plain Python, so every accuracy in Chapter 10 can be computed without the model. A *new* search needs a model, and even the same one may reply differently. Use `hsi-ad llm --client ...` to run one.
