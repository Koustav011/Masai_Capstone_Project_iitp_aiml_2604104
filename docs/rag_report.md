# RAG report (Part D)

Every number below is printed by `write_rag_report()`.

## D1. Chunking

- Section chunker: 12 chunks, one per policy (P01 to P12), each keeping its policy ID.
- Fixed-size chunker: 15 chunks of 200 characters over the whole 2976-character handbook.

Three fixed-size chunks that start or end in the middle of a word:

**F01** (characters 200 to 400, overlaps P01, P02):

```
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

**F02** (characters 400 to 600, overlaps P02):

```
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

**F03** (characters 600 to 800, overlaps P02, P03):

```
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

Cutting every 200 characters breaks words ('paym' + 'ent', 'pl' + 'aced') and sentences, and glues the end of one policy to the start of the next. A chunk can then hold half a rule, for example the refund timeline without the payment method it applies to, so an answer built from it can be incomplete or mix two policies.

## D2. Embeddings and cosine similarity

Both chunk sets are embedded with all-MiniLM-L6-v2: section matrix (12, 384), fixed-size matrix (15, 384). The code asserts 384 columns.

`cosine_sim(a, b) = dot(a, b) / (|a| x |b|)` was compared with scikit-learn's `cosine_similarity` on 30 random vector pairs. Largest absolute difference: 3.331e-16 (limit 1e-6).

## D3. Store and retrieve

The section store is `data/processed/policy_store_section.jsonl` and the fixed-size store is `data/processed/policy_store_fixed.jsonl`: plain text files with one JSON line per chunk holding its ID, policy ID, text and vector. `retrieve(query, k=3)` embeds the query with the same model, scores every chunk with `cosine_sim` and returns the top k, highest score first.

## D4. Retrieval evaluation (12 labelled questions)

A fixed-size chunk counts as correct when it overlaps the correct policy section. The keyword baseline scores each section chunk by the number of distinct query words it contains, after lowercasing and removing scikit-learn's English stop words.

| | hit@1 | hit@3 |
|---|---|---|
| Semantic, section chunks | 10/12 (83.3%) | 11/12 (91.7%) |
| Semantic, fixed-size chunks | 10/12 (83.3%) | 11/12 (91.7%) |
| Keyword baseline | 5/12 (41.7%) | 8/12 (66.7%) |

Note on the keyword baseline: ties go to the earlier policy, so 2 of its hit@3 results (Q1, Q3) reached the top three with no matching word at all.

Top-1 result of each method (score in brackets):

| # | question | correct | section top-1 | fixed top-1 | keyword top-1 |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 miss (0.357) | F00 (P01) OK (0.353) | P04 miss (2.000) |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 OK (0.474) | F02 (P02) OK (0.430) | P05 miss (1.000) |
| 3 | They forgot to include my raita | P03 | P03 OK (0.310) | F03 (P02/P03) OK (0.296) | P01 miss (0.000) |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 OK (0.214) | F04 (P03/P04) OK (0.229) | P04 OK (1.000) |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 OK (0.519) | F05 (P04/P05) OK (0.548) | P02 miss (2.000) |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 OK (0.607) | F07 (P06/P07) OK (0.504) | P01 miss (1.000) |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 OK (0.418) | F08 (P07) OK (0.494) | P07 OK (3.000) |
| 8 | Can I use two coupons together? | P08 | P08 OK (0.450) | F09 (P07/P08) OK (0.426) | P01 miss (0.000) |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 OK (0.468) | F11 (P09/P10) OK (0.376) | P09 OK (2.000) |
| 10 | The app freezes whenever I open the cart | P10 | P10 OK (0.539) | F12 (P10/P11) OK (0.388) | P10 OK (1.000) |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 OK (0.651) | F07 (P06/P07) miss (0.473) | P11 OK (4.000) |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P10 miss (0.312) | F12 (P10/P11) miss (0.357) | P02 miss (1.000) |

### Where and why methods failed

- Q1: keyword baseline failed, semantic search found P01 (fixed-size chunks). Vocabulary gap: 'reached after an hour' / 'wait' versus 'arrives 60 minutes or more after the promised ETA'.
- Q1: section chunks ranked P04 first instead of P01. Likely reason: the question starts with 'My food', which pulls it toward P04 Food Quality; the 'after an hour' delay is the real point but carries less weight in the sentence embedding.
- Q2: keyword baseline failed, semantic search found P02 (section chunks and fixed-size chunks). Vocabulary gap: 'money back' / 'bank account' versus 'refund' / 'original payment method'.
- Q3: keyword baseline failed, semantic search found P03 (section chunks and fixed-size chunks). Vocabulary gap: 'forgot to include' versus 'missing or incorrect item'.
- Q5: keyword baseline failed, semantic search found P05 (section chunks and fixed-size chunks). Vocabulary gap: 'debited' / 'did not go through' versus 'deducted' / 'not confirmed'.
- Q6: keyword baseline failed, semantic search found P06 (section chunks and fixed-size chunks). Vocabulary gap: 'pay by cash' versus 'Cash on Delivery'.
- Q8: keyword baseline failed, semantic search found P08 (section chunks and fixed-size chunks). Vocabulary gap: 'coupons' versus 'promo code'.
- Q11: fixed-size chunks ranked F07 (P06/P07) first instead of P11. Likely reason: the Gold rule is cut in two: F12 ends with 'Gold members get free delive' and F13 starts with 'ry on orders above 199 INR', so no chunk holds the whole rule, and F07 wins with its text about orders and payment.
- Q12: fixed-size chunks ranked F12 (P10/P11) first instead of P12. Likely reason: the escalation rule is cut across F13 ('stays unresolved for') and F14 ('48 hours is escalated'), so neither half matches well, and F12 wins because it mentions a problem that continues and a ticket.
- Q12: section chunks ranked P10 first instead of P12. Likely reason: 'my issue' and 'nobody solved' sound like a technical fault, so it lands on P10 App Problems; the handbook speaks of 'unresolved' tickets and 'escalation', words the question never uses.

## D5. Prompt and mock LLM

`build_prompt(query, chunks, history)` in `src/llm.py` returns one string with the labelled sections Goal, Context (each chunk prefixed with its source tag, such as [P05] or [MEMORY]), Constraint, Format and Example (one cited answer and one refusal). The static part is saved as `prompts/system_prompt.md`. `mock_llm` is deterministic and makes no network call: it reads only the Context, answers from the first chunk and ends with its tag, and returns exactly "No policy found for this question." when the context is marked insufficient.

## D6. Hallucination check

Evidence for MIN_SCORE: the lowest top-1 score among the 12 in-scope questions is 0.2139 and the highest among the 3 out-of-scope questions is 0.1094. The two groups do not overlap, so MIN_SCORE is set halfway between them: 0.162.

| question | expected | top-1 score | correct |
|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | 0.3566 | NO |
| How long until the money is back in my bank account after cancelling? | P02 | 0.4740 | yes |
| They forgot to include my raita | P03 | 0.3104 | yes |
| The biryani was stone cold and soggy when it arrived | P04 | 0.2139 | yes |
| Amount debited from my UPI but the order did not go through | P05 | 0.5192 | yes |
| Can I pay by cash for a 3000 rupee order? | P06 | 0.6065 | yes |
| I changed my mind right after placing the order, any charge? | P07 | 0.4182 | yes |
| Can I use two coupons together? | P08 | 0.4497 | yes |
| I got a new SIM and need to update my registered number | P09 | 0.4682 | yes |
| The app freezes whenever I open the cart | P10 | 0.5391 | yes |
| Do Gold members pay delivery fee on small orders? | P11 | 0.6513 | yes |
| Nobody solved my issue for three days, who do I talk to? | P12 | 0.3118 | NO |
| What is the capital of Australia? | refuse | 0.0471 | yes |
| Recommend a good laptop under 60000 rupees | refuse | 0.1094 | yes |
| How do I invest in mutual funds? | refuse | 0.0155 | yes |

- In-scope questions answered with the correct policy ID: 10 of 12.
- In-scope questions wrongly refused by this threshold: 0.
- Out-of-scope questions correctly refused: 3 of 3.
- In-scope misses (Q1, Q12) are answered from the wrong policy, not refused: their top-1 score is above MIN_SCORE, so a score threshold cannot catch a wrong-but-confident match.

## D7. RAG versus fine-tuning

- The handbook changes often: the 30-minute and 60-minute delay limits could change next month.
- With retrieval, the answer is read from the current policy text at question time.
- A policy change is then one edit to the handbook and a rebuild of 12 vectors, which takes seconds.
- A fine-tuned model keeps the old numbers in its weights until it is trained again.
- Every change would need new examples, a training run and new tests.
- Until then it would confidently quote the old rule.
- Retrieval also cites the policy ID, so a care agent can check the answer, and it can refuse.
- A trained model is the better tool for refund risk (Part B): no document says which order will end in a refund, so the pattern has to be learned from past orders.
