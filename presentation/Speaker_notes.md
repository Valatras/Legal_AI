## 1 · 00:00 – 00:30   |   BellAI | Access to justice at work

Imagine receiving a contract amendment on Monday and being asked to sign by Friday. What would you need to understand before that meeting? BellAI helps a worker frame that question, check sources and prepare for a conversation with an adviser. I will follow one case through the system, examine where it fails and show the environmental cost of different designs.

Source: Belgium    /    AI project    /    December 2026

## 2 · 00:30 – 01:35   |   What does access to justice mean at work?

SDG 16 is Peace, Justice and Strong Institutions. Target 16.3 calls for the rule of law and equal access to justice. People may struggle to identify a relevant source or formulate a question before seeking help. Our proposed contribution is to reduce that first information barrier. SDG 8, Decent Work and Economic Growth, connects this ambition to labour rights and safe working conditions. We have evaluated software behaviour. Measuring whether people actually obtain advice or resolve disputes would require a separate user study.

https://sdgs.un.org/goals/goal16
https://sdgs.un.org/goals/goal8

Source: United Nations   /   sdgs.un.org/goals/goal16  ·  Target 16.3      +      sdgs.un.org/goals/goal8  ·  Target 8.8

## 3 · 01:35 – 02:25   |   “Do I have to sign by Friday?”

The worker reports public criticism, a warning and a proposed transfer. Some facts support the complaint, while the employer has documented prior mistakes. The worker wants to keep the job. A useful answer must separate events from assumptions, clarify the document involved and identify what should be checked before Friday. The screenshot is the French interface with a demonstration account. The same pipeline is available in the terminal.

Source: Fictional case adapted from demo/README.md, scenario 09   ·   BellAI interface with sample data

## 4 · 02:25 – 03:45   |   One conversation, two reasoning paths

The browser sends the signed-in user’s message to FastAPI. The backend restores the thread from SQLite and runs the input checks. Intake can ask two clarification questions across separate HTTP requests. Pydantic validates a standalone request and its type. Python chooses a branch. A general question goes to Direct. A personal case goes to two advocates and a neutral judge. Both paths end in Review. Only Intake and Review receive the selected conversation history. The web service persists the visible exchange, context state and trace together. The terminal reuses these functions.

Source: Implementation   /   web/pipeline.py  ·  src/ia/step1_intake → step4_review  ·  Docker Compose

## 5 · 03:45 – 04:45   |   The safety filter must distinguish intent

A local length check comes first. The default configuration lets an in-domain request pass if no suspicious term matches. Other requests go to a Ministral 3B classifier that can refuse injections, illegal assistance, personal data requests and unrelated questions. An invalid classifier response blocks the request. Both examples contain a risky word, but the second worker needs protection. The alternative applies strict rules and sends the remaining cases to a judge. Both achieved the same decision accuracy on this split. False positives are measured among legitimate prompts and false negatives among disallowed prompts.

Source: BellAI   /   eval/ablation_table.md   ·   Test split, 14 December 2026  ·  38 safety cases

## 6 · 04:45 – 05:50   |   Intake turns a story into a routing decision

The prompt includes the date, user language and conversation history. It asks for one relevant clarification at a time, without giving legal advice. Python adds the session username separately. The Pydantic schema restricts request_type to two labels. The examples distinguish a personal detail from a request about personal options. Six examples are configured. One example classified 27 of 28 correctly versus 25 for six examples. That two-item gap is too small to treat as a universal result. Try more example selections on held-out data.

Source: BellAI   /   eval/ablation_table.md   ·   Test split, 14 December 2026  ·  28 classification prompts  ·  src/ia/step1_intake/intake.py

## 7 · 05:50 – 06:50   |   When does a second perspective help?

A definition of a contract amendment can be answered directly. A request to assess a specific amendment calls for competing interpretations. In each of two rounds the defence speaks first and the opposing agent sees the earlier arguments. The judge synthesises the record and can consult tools. Review then adapts the wording to the conversation. These are roles played by the same model family. Agreement between them does not establish truth. The timeline and objections below illustrate the fictional scenario.

Source: Implementation   /   step2_routing/routing.py  ·  step3_adversarial/adversarial.py  ·  step4_review/review.py

## 8 · 06:50 – 08:05   |   How BellAI finds the relevant legal text

Retrieval-augmented generation gives the model passages it can cite. We extract PDF text, remove repeated headers and footers, preserve article and page metadata, and split long passages into 1,500-character chunks with 200 characters of overlap. BM25 rewards matching terms and gives extra weight to article numbers. Chroma stores Mistral embeddings for semantic search. Reciprocal rank fusion sums one divided by sixty plus the rank for each list. The test checks expected document IDs and text anchors. A missing match may indicate imperfect retrieval or a strict reference criterion. We count a hit only when all required passages appear in the top five. The reciprocal rank uses the last required passage, with zero for incomplete retrieval. Hybrid MRR is 0.45.

Source: BellAI   /   eval/ablation_table.md   ·   Test split, 14 December 2026  ·  34 retrieval questions  ·  src/ia/RAG/

## 9 · 08:05 – 09:05   |   When can agents use each tool?

LangChain exposes typed tools to the model. The Python loop allows up to three rounds. The date function handles unequal month lengths and leap years. Calendar duration alone does not establish legal seniority. Only the two adversarial agents and the judge may request the web after a local search. If there are passages, a model checks their sufficiency. Keywords are matched locally against links from the Belgian employment service and ONEM. A missing personal fact calls for clarification. A search attempt does not guarantee a useful official source. The tool names shown are the actual function names.

Source: Source   /   src/ia/RAG/rag_tool.py  ·  src/ia/tools/  ·  src/ia/config.py

## 10 · 09:05 – 10:10   |   Does the answer follow the evidence?

There are two judges. The neutral debate judge synthesises arguments. The RAG verifier tests whether passages support a proposed answer. On the direct path, Review receives that verdict when local passages exist. For calibration, we compare labels assigned by construction with the verifier’s binary verdict on faithful, altered or unrelated answers. Kappa subtracts expected agreement from observed agreement and normalises by the remaining possible agreement. A high score is encouraging for this narrow task. A synthetic benchmark cannot establish the correctness of a legal recommendation or alignment with every user need.

Source: BellAI   /   eval/ablation_table.md   ·   Test split, 14 December 2026  ·  97 labelled examples  ·  eval/evaluate.py → eval_judge

## 11 · 10:10 – 11:20   |   What survives when the context shrinks?

SQLite stores the full thread, the running summary, its offset and any pending clarification. The context manager selects what Intake and Review receive. A sliding window drops old messages. The incremental approach summarises each outgoing batch. Compaction waits for a threshold, then merges older turns into the previous summary. The application uses 4,000 estimated tokens and keeps 20 recent messages. The short test uses 300 and four to force compression. The estimate counts two reads of context and actual summary inputs. In one dialogue the window preserved the meeting day but lost the employer, city and corrected year. Longer sessions are needed to identify a break-even point.

Source: Source   /   eval/memory_eval/results.csv  ·  Two scripted dialogues, eight facts  ·  Input estimates include summary prompts

## 12 · 11:20 – 12:25   |   How we scored a complete answer

Development examples support iteration. The reported test split has 34 questions with expected facts and six without a corpus answer. For the first group the answer must include every required fact using an accepted wording. A regular expression looks for abstention in the second group. Refusals can therefore score as abstentions. In the ablation pipeline Intake gets empty clarification replies. The assistant matched 25 fact sets and three abstentions. That is 28 of 40 overall. One item changes the overall score by 2.5 points and abstention by 16.7 points. The direct-only evaluator is a separate experiment.

Source: Source   /   eval/build_benchmark.py  ·  eval/evaluate.py  ·  eval/ablations.py  ·  eval/pareto.csv

## 13 · 12:25 – 13:40   |   Which components earned their place?

The ablation design changes one component at a time and replays the same questions. The largest observed gap concerns local search. Removing debate changes about two answers and needs replication. Removing Review or verification barely changes this metric, which does not measure prose quality or the quality of citations. Removing Intake and routing makes the system cheaper while losing its interactive path. The web-disabled run scored higher even though the baseline used no web on the answerable items. This cautions against causal interpretations of a single run.

Source: BellAI   /   eval/ablation_table.md   ·   Test split, 14 December 2026  ·  Fact coverage on 34 answerable questions

## 14 · 13:40 – 14:40   |   Where could BellAI mislead a worker?

Return to the worker in Liège. The time between a complaint and a warning can motivate a question without establishing causation. An answer can cite a general rule without knowing what the unsigned document contains. The verifier may flag uncertainty but there is no independent output blocker. We should test the proposed safeguards with legal specialists and adversarial prompts. The guardrail should also distinguish a person reporting misconduct from someone requesting help with it. These are failure scenarios and proposed fixes, not claims about observed user outcomes.

Source: Failure analysis   /   demo/README.md  ·  eval/ablation_table.md  ·  src/ia/RAG/rag_tool.py

## 15 · 14:40 – 15:35   |   Each answer has an execution trace

During generation the web client reads a stream of JSON lines. After generation a response_traces row links the assistant message to the selected route and tools grouped by step. A tool call records an execution, even if it returned nothing. Each conversation belongs to one account. The trace excludes prompts and tool arguments. SQLite still stores the conversation text in clear text, so this is a local prototype. The CLI keeps detailed JSONL logs. Separately, the LangChain callback collects token usage and feeds the impact tracker. This lets us connect design choices with resource use.

Source: Source   /   web/progress.py  ·  web/schema.sql  ·  src/ia/session_log.py  ·  src/ia/impact.py

## 16 · 15:35 – 16:45   |   What does a question cost in emissions?

The table reports mean estimated greenhouse gas emissions across the test set. The no-debate configuration still runs Intake. It saves about 74 percent per question on this run. The two values are averages over a mixture of questions. They are not measurements of individual routes. One actual logged request illustrates the scale of repeated calls, with more than 68,000 input tokens across 15 calls. EcoLogits estimates generation impacts using the model and token counts. The current implementation does not fully account for input processing, local retrieval, embeddings or HTTP traffic. A low number is not a full lifecycle estimate.

Source: BellAI   /   eval/ablation_table.md   ·   Test split, 14 December 2026  ·  EcoLogits estimates  ·  src/ia/impact.py

## 17 · 16:45 – 18:00   |   Which model mix is worth the extra cost?

Read the plot from left to right on a logarithmic emissions axis. Higher is better on the vertical axis. Gold points are Pareto efficient in this sample. The cheapest model mix uses Ministral 3B throughout. Our baseline uses Mistral Small for reasoning and Ministral for safety. The most accurate mix promotes defence, opposition and judge to Large. Its score rises from 70 to 82.5 percent at about 14.3 times the estimated emissions. Two efficient points are experimental ablations that change functionality. With 40 questions, small differences should be retested. A useful next experiment routes only difficult cases to the larger models.

Source: Source   /   eval/pareto.csv  ·  eval/pareto_results.json  ·  13 configurations  ·  Overall score on 40 questions

## 18 · 18:00 – 19:05   |   Lower emissions per query can still add up

These are scenarios, not usage forecasts. With the same workload mix and constant rates, multiplying 10,000 questions by the baseline gives 1.77 kilograms of CO₂ equivalent. The cheaper no-debate path gives 0.46 kilograms at the same volume, but it changes quality. At 40,000 questions that alternative reaches 1.85 kilograms, slightly above the original total. That is a possible rebound effect. No increase in real demand has been measured. We should monitor both per-answer cost and monthly totals, and verify that quality and safety stay acceptable.

Source: Illustrative monthly scenarios   /   Questions × gCO₂e per question ÷ 1,000   ·   Rates from eval/pareto.csv

## 19 · 19:05 – 20:00   |   What should the worker take away?

Back to Friday. Our intended outcome is that the worker can take a clear chronology, the proposed amendment and specific questions to someone qualified to advise them. We can already trace how the system answered. Retrieval contributed the largest observed fact-coverage difference, while large-model debate was expensive. Our next priorities are citation checks, testing selective escalation and measuring whether people can identify the right next step after using BellAI. That last measure brings us back to access to justice. Thank you.

Source: BellAI    /    SDG 16.3    ·    SDG 8.8    /    Questions and discussion

## 20 · Q&A   |   Appendix A   /   Reading the benchmarks

Use this page for questions about denominators. The separate standalone Intake run reports 96%, whereas the six-shot prompting experiment reports 89%. Do not mix the two runs. Kappa is (observed agreement minus chance agreement) divided by (one minus chance agreement). Judge calibration uses cases labelled by construction. The memory estimate counts two reads of context and adds summary inputs. A web attempt and a usable source are separate outcomes.

Source: Reference   /   eval/ablation_table.md  ·  eval/memory_eval/README.md  ·  eval/evaluate.py

## 21 · Q&A   |   Appendix B   /   Sources and reproducibility

The reported figures come from the project’s archived evaluation outputs. The PowerPoint does not imply a fresh evaluation of the latest commit. For a replication, pin the model versions, record the Git hash, keep the test set untouched during tuning, disable tools at execution time and repeat the trials. The selected case is fictional.

https://sdgs.un.org/goals/goal16
https://sdgs.un.org/goals/goal8

Source: BellAI    /    Data snapshot: 14 December 2026    ·    Interface and trace implementation: December 2026