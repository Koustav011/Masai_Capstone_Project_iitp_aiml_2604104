# Agent report (Part E)

Every result below is produced by `write_agent_report()`.

## E1. Tools

`src/tools.py` has four plain functions, each returning a dictionary: `get_order_details`, `check_delay_compensation` (policy P01: 60+ minutes INR 100, 30+ minutes INR 50, otherwise INR 0), `predict_refund_risk` (Part A features + `models/model_v2.pkl` + `RISK_THRESHOLD`) and `search_policy` (Part D retrieval, top 3). A malformed or unknown order ID returns `{"error": ...}` instead of raising.

## E2. The agent loop and its rule table

`run_agent(message, session)` in `src/agent.py` runs four stages. **Perceive**: the raw text, any possible order ID (ORD followed by a digit) found by a regular expression, and the category from `classify_ticket`. **Reason**: the rules below are checked from top to bottom and the first match decides; the reason is written as a Thought. **Act**: the chosen tools are called. **Observe**: tool results, key facts and recalled turns go into the Context of `build_prompt`, and `mock_llm` writes the answer. Every trace entry has the keys thought, action, action_input and observation.

| rule | when | what the agent does |
|---|---|---|
| R1 | empty or whitespace-only message | refuse politely, no tool |
| R2 | a token starting with ORD and a digit that is not ORD + 6 digits | refuse politely, no tool |
| R3 | a well-formed order ID in the message, whatever the class or other words | get_order_details; if not found refuse, else check_delay_compensation + predict_refund_risk |
| R4 | asks for their name, their order or an earlier question (memory phrases) | answer from the key facts or vector memory, no tool; say so politely if there is nothing to recall |
| R5 | no order ID, but one is remembered and the message is about lateness or compensation (late words, or class late_delivery without the word refund) | same tools as R3, on the remembered order |
| R6 | only a greeting or introduction | greet from the key facts, no tool |
| R7 | anything else (a policy question) | search_policy; refuse if top-1 score < MIN_SCORE |

The class label only matters for R5 (class late_delivery lets a remembered order ID be used); any well-formed order ID in the message triggers R3 whatever the class. R3 comes before the memory rule, so words such as 'remind me' cannot hide an order ID. If an order is not found, it is not kept as the remembered order.

## E3. Validation behaviour

**Empty message** (`'   '`): tools called: none.

- Answer: Sorry, I can't help with that yet: your message was empty. Please check and send it again.
- Trace: thought "R1: the message is empty, so there is nothing to act on.", action `none`, input `None`

**Malformed order ID** (`'Where is ORD00026?'`): tools called: none.

- Answer: Sorry, I can't help with that yet: 'ORD00026' is not a valid order ID (it should look like ORD000123). Please check and send it again.
- Trace: thought "R2: 'ORD00026' is not ORD followed by six digits, so no tool is called.", action `none`, input `ORD00026`

**Unknown order ID** (`'ORD999999 never reached me'`): tools called: get_order_details.

- Answer: Sorry, I can't help with that yet: Order ORD999999 was not found. Please check and send it again.
- Trace: thought "R3: order ORD999999 is involved, so look it up first.", action `get_order_details`, input `ORD999999`

## E4. Memory

`src/memory.py` has a `Memory` class with three parts. The **conversation buffer** keeps every turn as {role, text}. The **key facts** dictionary holds name ('I am' / 'My name is'), city ('from') and the last order ID that was found, always read with `.get()` and a default. The **vector memory** embeds every user turn with all-MiniLM-L6-v2 and `recall(query, k=2)` returns the most similar past turns by cosine similarity. `history_for_prompt()` returns only the most recent turns that fit in MAX_CONTEXT_TOKENS = 150 words; older turns leave the buffer view but stay in the key facts and vector memory. Every prompt with a usable context gets the key facts, the buffer view and up to two recalled turns; when no policy is close enough, the context is only marked insufficient so that the refusal is exact.

## E5. Scripted 12-turn session

| turn | user | answer | tools | buffer_tokens | older_turns_dropped | recalled |
|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav, how can I help with your order today? [MEMORY] | none | 17 | no | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 68 | no | turn 1 (0.183) |
| 3 | Will I get any compensation for it? | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 120 | no | turn 1 (0.073); turn 2 (0.063) |
| 4 | Also what is the refund timeline for UPI? | P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 109 | yes | turn 3 (0.214); turn 2 (0.103) |
| 5 | Can I use two promo codes next time? | P08 - Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 150 | yes | turn 3 (0.162); turn 2 (0.132) |
| 6 | How do I change my registered mobile number? | P09 - Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 147 | yes | turn 5 (0.225); turn 1 (0.146) |
| 7 | Do Gold members get free delivery? | P11 - Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 133 | yes | turn 3 (0.207); turn 5 (0.159) |
| 8 | The app freezes on the cart page. | P10 - App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 137 | yes | turn 3 (0.132); turn 7 (0.086) |
| 9 | What is the cancellation fee after the restaurant accepts? | P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 144 | yes | turn 4 (0.265); turn 3 (0.246) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | P06 - Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 148 | yes | turn 7 (0.406); turn 5 (0.193) |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav from Pune, and the order you complained about is ORD000266. [MEMORY] | memory.facts | 130 | yes | turn 2 (0.233); turn 10 (0.184) |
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

### Extra tests beyond the brief

| # | earlier messages | message | tools | answer | passes |
|---|---|---|---|---|---|
| 1 | - | What did I ask earlier about refunds? | memory.recall | You have not asked me anything earlier in this chat. What would you like to know? | yes |
| 2 | - | How do I cancel before pickup? | search_policy | P07 - Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | yes |
| 3 | - | Will ORD000047 get compensation? I asked before | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000047 was promised in 41 minutes and arrived in 99, a delay of 58 minutes. Under policy P01 this earns a wallet credit of INR 50, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |
| 4 | - | Remind me how late ORD000266 was. | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |
| 5 | - | Remind me about ORD999999. | get_order_details | Sorry, I can't help with that yet: Order ORD999999 was not found. Please check and send it again. | yes |
| 6 | - | MY ORDER ORD000266 WAS LATE. | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |
| 7 | - | Hi, my food was cold and stale | search_policy | P04 - Food Quality Complaints: Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | yes |
| 8 | My order ORD000266 was very late. | My refund is not credited. How long do card refunds take? | search_policy | P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | yes |
| 9 | My order ORD000266 was very late. / ORD999999 never reached me | Will I get any compensation? | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000266 was promised in 30 minutes and arrived in 134, a delay of 104 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |
| 10 | - | ORD000001 was late | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000001 was promised in 31 minutes and arrived in 60, a delay of 29 minutes. That is under the 30 minutes policy P01 needs, so no delay credit applies (INR 0). [P01] | yes |
| 11 | - | ORD000009 was late | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000009 was promised in 37 minutes and arrived in 67, a delay of 30 minutes. Under policy P01 this earns a wallet credit of INR 50, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |
| 12 | - | ORD003072 was late | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD003072 was promised in 35 minutes and arrived in 94, a delay of 59 minutes. Under policy P01 this earns a wallet credit of INR 50, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |
| 13 | - | ORD002098 was late | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD002098 was promised in 25 minutes and arrived in 85, a delay of 60 minutes. Under policy P01 this earns a wallet credit of INR 100, added automatically within 24 hours. Its refund risk is high, so a care executive will review it. [P01] | yes |

13 of 13 extra tests pass.

## E7. Single agent or several

- I built one agent because the job is small: a message needs at most three tool calls.
- All tools run in one process, and one rule table keeps every decision easy to trace and test.
- Splitting it now would add hand-offs and more places to lose context, without better answers.
- I would split it if there were many more tools, slow outside systems, or different access rights.
- **Router agent**: checks the message and order ID; hands on the category and a valid order ID.
- **Order agent**: runs the three order tools; hands on the delay, the credit and the risk flag.
- **Policy agent**: runs search_policy with MIN_SCORE; hands on the cited policy text.
- The router then combines these with the memory, writes the answer, and sends high-risk orders to a person.
