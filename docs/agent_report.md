# Agent report (Part E)

Every result below is produced by `write_agent_report()`.

## E1. Tools

`src/tools.py` has four plain functions, each returning a dictionary: `get_order_details`, `check_delay_compensation` (policy P01: 60+ minutes INR 100, 30+ minutes INR 50, otherwise INR 0), `predict_refund_risk` (Part A features + `models/model_v2.pkl` + `RISK_THRESHOLD`) and `search_policy` (Part D retrieval, top 3). A malformed or unknown order ID returns `{"error": ...}` instead of raising.

## E2. The agent loop and its rule table

`run_agent(message, session)` in `src/agent.py` runs four stages. **Perceive**: the raw text, any `ORD...` token found by a regular expression, and the category from `classify_ticket`. **Reason**: the rules below are checked from top to bottom and the first match decides; the reason is written as a Thought. **Act**: the chosen tools are called. **Observe**: tool results, key facts and recalled turns go into the Context of `build_prompt`, and `mock_llm` writes the answer. Every trace entry has the keys thought, action, action_input and observation.

| rule | when | what the agent does |
|---|---|---|
| R1 | empty or whitespace-only message | refuse politely, no tool |
| R2 | an ORD... token that is not ORD + 6 digits | refuse politely, no tool |
| R3 | asks about name, order or earlier questions (memory words) | answer from memory, no tool |
| R4 | well-formed order ID in the message, or a remembered one when the message is about lateness or compensation (late words or class late_delivery) | get_order_details; if not found refuse, else check_delay_compensation + predict_refund_risk |
| R5 | greeting with no question | greet from key facts, no tool |
| R6 | anything else (a policy question) | search_policy; refuse if top-1 score < MIN_SCORE |

The class label only matters for R4 (class late_delivery lets a remembered order ID be used); any well-formed order ID in the message triggers R4 whatever the class.

## E3. Validation behaviour

**Empty message** (`'   '`): tools called: none.

- Answer: Sorry, I can't help with that yet: your message was empty. Please check and send it again.
- Trace: thought "R1: the message is empty, so there is nothing to act on.", action `none`, input `None`

**Malformed order ID** (`'Where is ORD00026?'`): tools called: none.

- Answer: Sorry, I can't help with that yet: 'ORD00026' is not a valid order ID (it should look like ORD000123). Please check and send it again.
- Trace: thought "R2: 'ORD00026' is not ORD followed by six digits, so no tool is called.", action `none`, input `ORD00026`

**Unknown order ID** (`'ORD999999 never reached me'`): tools called: get_order_details.

- Answer: Sorry, I can't help with that yet: Order ORD999999 was not found. Please check and send it again.
- Trace: thought "R4: order ORD999999 is involved, so look it up first.", action `get_order_details`, input `ORD999999`

## E4. Memory

`src/memory.py` has a `Memory` class with three parts. The **conversation buffer** keeps every turn as {role, text}. The **key facts** dictionary holds name ('I am' / 'My name is'), city ('from') and the last order ID, always read with `.get()` and a default. The **vector memory** embeds every user turn with all-MiniLM-L6-v2 and `recall(query, k=2)` returns the most similar past turns by cosine similarity. `history_for_prompt()` returns only the most recent turns that fit in MAX_CONTEXT_TOKENS = 150 words; older turns leave the buffer view but stay in the key facts and vector memory. Every prompt gets the key facts, the buffer view and any recalled turns.

## E5. Scripted 12-turn session

| turn | user | answer | tools | buffer_tokens | older_turns_dropped | recalled |
|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav, how can I help with your order today? [MEMORY] | none | 17 | no | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 68 | no | - |
| 3 | Will I get any compensation for it? | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 120 | no | - |
| 4 | Also what is the refund timeline for UPI? | P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 109 | yes | - |
| 5 | Can I use two promo codes next time? | P08 - Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 150 | yes | - |
| 6 | How do I change my registered mobile number? | P09 - Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 147 | yes | - |
| 7 | Do Gold members get free delivery? | P11 - Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 133 | yes | - |
| 8 | The app freezes on the cart page. | P10 - App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 137 | yes | - |
| 9 | What is the cancellation fee after the restaurant accepts? | P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 144 | yes | - |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 148 | yes | - |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav from Pune, and the order you complained about is ORD000266. [MEMORY] | memory.facts | 130 | yes | - |
| 12 | What did I ask earlier about changing my number? | In turn 6 you asked: "How do I change my registered mobile number?" (similarity 0.573). [MEMORY] | memory.recall | 146 | yes | turn 6 (0.573); turn 11 (0.292) |

- Turn 3 has no order ID; the order came from the **key facts** (last_order_id), giving the delay of 104 minutes and INR 100 under P01.
- Turn 11 is answered from the **key facts** (name Aarav, order ORD000266) although the early turns had already been dropped from the buffer view (dropped: yes).
- Turn 12 is answered by **vector-memory recall**: turn 6 (0.573); turn 11 (0.292); the top recalled turn is turn 6, the registered mobile number question.

## E6. Scenario evaluation (fresh session each)

| # | message | tools | delay_min | compensation_inr | expected | matches |
|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104 | 100 | delay 104, INR 100, P01 | yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 58 | 50 | delay 58, INR 50, P01 | yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 30 | 50 | delay 30, INR 50, P01 | yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29 | 0 | delay 29, INR 0 | yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | delay 8, INR 0 | yes |
| 6 | ORD999999 never reached me | get_order_details | - | - | only get_order_details, then a polite refusal | yes |
| 7 | Where is ORD00026? | none | - | - | malformed ID rejected, no tool called | yes |
| 8 | How long does a card refund take? | search_policy | - | - | search_policy, P02 cited | yes |

8 of 8 scenarios match the expected result, including the boundary cases of 30 minutes (INR 50) and 29 minutes (INR 0).

## E7. Single agent or several

I built a single agent because the job is small and the steps are short: one message leads to at most three tool calls, all tools run in the same process, and a fixed rule table keeps every decision easy to trace and test. Splitting it would add hand-offs, more places to lose context and more failure points without making the answers better.

I would split it when the work grows: for example many more tools, slow external systems, or tasks that need different permissions. Then I would use three agents. A **Router agent** classifies the message and validates the order ID, and hands on the category and a clean order ID. An **Order agent** runs get_order_details, check_delay_compensation and predict_refund_risk, and hands on the delay, the credit and the risk flag. A **Policy agent** runs search_policy with MIN_SCORE and hands on the cited policy chunks. The router then combines the results with the memory and writes the final answer, and any high-risk order is passed to a human reviewer.
