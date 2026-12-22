# Text report (Part C)

Every number below is printed by `write_text_report()` on `data/raw/tickets.csv`.

## C1. Text cleaning

`clean_text` lowercases, removes web addresses, order references (`order #ORD000123`), mentions and hashtags with regular expressions, removes punctuation and digits, and splits into words. `preprocess` also removes scikit-learn's English stop words and applies Porter stemming (NLTK). Checked on all 900 tickets: no web address, mention, hashtag, order reference, punctuation or digit is left.

| original | clean_text | preprocess |
|---|---|---|
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162 | cancelled my order last week and the money has not returned please help | cancel order week money return help |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue | kyc verif stuck continu |
| MY ORDER IS VERY LATE, IT WAS SUPPOSED TO ARRIVE 49 MINUTES AGO, VERY DISAPPOINTED order #ORD003975 | my order is very late it was supposed to arrive minutes ago very disappointed | order late suppos arriv minut ago disappoint |

### Stemming versus lemmatization

| word | Porter stem (chosen) | WordNet lemma |
|---|---|---|
| delivered | deliv | deliver |
| verification | verif | verification |
| continue | continu | continue |

I chose stemming. For routing we only need words with the same meaning to land in the same bucket, and stemming does that quickly without a dictionary; the odd-looking stems do not matter because only the classifier reads them.

## C2. Bag of Words and TF-IDF

Vocabulary size: 170 stemmed terms.

| | shape | zero_cells_pct |
|---|---|---|
| Bag of Words | (900, 170) | 96.13 |
| TF-IDF | (900, 170) | 96.13 |

### tfidf_manual for ticket row 0 and the term `refund`

Ticket: "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed words (5): promis, refund, come, account, disappoint

- TF = count of the term / total terms = 1 / 5 = 0.200000
- IDF = ln(total tickets / tickets containing the term) = ln(900 / 129) = 1.942582
- TF-IDF = 0.200000 x 1.942582 = 0.388516
- `tfidf_manual(prepped, 0, 'refund')` returns 0.388516

Top five terms of this ticket under `tfidf_manual`:

| term | tfidf_manual |
|---|---|
| come | 0.716704 |
| promis | 0.562682 |
| account | 0.522548 |
| disappoint | 0.507943 |
| refund | 0.388516 |

## C3. Class balance

| | tickets |
|---|---|
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## C4. Classifier 1: TF-IDF + logistic regression

80/20 split, random_state=42, stratified on category (720 train, 180 test, 30 test tickets per category). The TF-IDF vectoriser is fitted inside the pipeline on training tickets only. Saved to `models/ticket_tfidf_v1.pkl`.

| | precision | recall | f1-score | support |
|---|---|---|---|---|
| late_delivery | 0.935 | 0.967 | 0.951 | 30.0 |
| wrong_or_missing_item | 0.935 | 0.967 | 0.951 | 30.0 |
| payment_failure | 0.938 | 1.0 | 0.968 | 30.0 |
| refund_status | 1.0 | 0.9 | 0.947 | 30.0 |
| food_quality | 1.0 | 0.933 | 0.966 | 30.0 |
| app_or_account | 0.903 | 0.933 | 0.918 | 30.0 |

Macro-F1: 0.9500

Confusion matrix (rows = true category):

| | pred late_delivery | pred wrong_or_missing_item | pred payment_failure | pred refund_status | pred food_quality | pred app_or_account |
|---|---|---|---|---|---|---|
| true late_delivery | 29 | 0 | 0 | 0 | 0 | 1 |
| true wrong_or_missing_item | 1 | 29 | 0 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 30 | 0 | 0 | 0 |
| true refund_status | 0 | 1 | 1 | 27 | 0 | 1 |
| true food_quality | 0 | 1 | 0 | 0 | 28 | 1 |
| true app_or_account | 1 | 0 | 1 | 0 | 0 | 28 |

## C5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (`clean_text`, not stemmed) and encoded with all-MiniLM-L6-v2; the code asserts the matrix has 384 columns. Network: Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6), trained full-batch with nn.CrossEntropyLoss on raw logits and integer labels, Adam with learning rate 0.001 and weight decay 0.0001, 200 epochs, using the five steps in order: clear gradients, forward pass, loss, backward pass, update. Saved to `models/ticket_mlp_v1.pt`.

Regularization: dropout of 0.3 plus a small weight decay. The network has about 50,000 weights but only 720 training tickets, so without them it could memorise the training set instead of learning patterns that carry over to new tickets.

Loss every 10 epochs (the test loss is only watched, never used for training):

| | train_loss | test_loss_monitor_only |
|---|---|---|
| 10 | 1.685 | 1.669 |
| 20 | 1.512 | 1.49 |
| 30 | 1.288 | 1.263 |
| 40 | 1.043 | 1.01 |
| 50 | 0.796 | 0.765 |
| 60 | 0.59 | 0.562 |
| 70 | 0.442 | 0.414 |
| 80 | 0.344 | 0.314 |
| 90 | 0.275 | 0.248 |
| 100 | 0.226 | 0.204 |
| 110 | 0.204 | 0.173 |
| 120 | 0.174 | 0.151 |
| 130 | 0.151 | 0.134 |
| 140 | 0.142 | 0.122 |
| 150 | 0.122 | 0.112 |
| 160 | 0.106 | 0.104 |
| 170 | 0.103 | 0.097 |
| 180 | 0.098 | 0.092 |
| 190 | 0.084 | 0.087 |
| 200 | 0.079 | 0.083 |

Evaluated with `net.eval()` and `torch.no_grad()`, so the test set changes no weights. Train accuracy 0.9903, test accuracy 0.9778.

| | precision | recall | f1-score | support |
|---|---|---|---|---|
| late_delivery | 1.0 | 0.967 | 0.983 | 30.0 |
| wrong_or_missing_item | 0.968 | 1.0 | 0.984 | 30.0 |
| payment_failure | 1.0 | 1.0 | 1.0 | 30.0 |
| refund_status | 0.966 | 0.933 | 0.949 | 30.0 |
| food_quality | 1.0 | 0.967 | 0.983 | 30.0 |
| app_or_account | 0.938 | 1.0 | 0.968 | 30.0 |

Macro-F1: 0.9778

Confusion matrix (rows = true category):

| | pred late_delivery | pred wrong_or_missing_item | pred payment_failure | pred refund_status | pred food_quality | pred app_or_account |
|---|---|---|---|---|---|---|
| true late_delivery | 29 | 0 | 0 | 0 | 0 | 1 |
| true wrong_or_missing_item | 0 | 30 | 0 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 30 | 0 | 0 | 0 |
| true refund_status | 0 | 1 | 0 | 28 | 0 | 1 |
| true food_quality | 0 | 0 | 0 | 1 | 29 | 0 |
| true app_or_account | 0 | 0 | 0 | 0 | 0 | 30 |

The training and test loss fall together and end close (0.079 and 0.083), and train accuracy (0.990) is close to test accuracy (0.978), so there is no sign of overfitting on this split. However, 105 of the 180 test tickets have the same cleaned text as a training ticket, because the generator reuses sentences, so the score says little about completely new wording.

## C6. Comparison and error analysis

| | TF-IDF + LR | Embeddings + MLP |
|---|---|---|
| late_delivery | 0.951 | 0.983 |
| wrong_or_missing_item | 0.951 | 0.984 |
| payment_failure | 0.968 | 1.0 |
| refund_status | 0.947 | 0.949 |
| food_quality | 0.966 | 0.983 |
| app_or_account | 0.918 | 0.968 |
| macro-F1 | 0.95 | 0.978 |

| # | classifier | ticket text | true | predicted | likely cause |
|---|---|---|---|---|---|
| 1 | Embeddings + MLP | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Second complaint: the 'also' part about a wrong item outweighed the refund request. |
| 2 | Embeddings + MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Second complaint: the 'also' part about the app crashing outweighed the refund request. |
| 3 | Embeddings + MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Second complaint plus vocabulary overlap: 'refund' is a strong refund_status word, so it outweighed the cold food. |
| 4 | Embeddings + MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | Second complaint: the 'also' part about the promo code screen outweighed the late delivery. |
| 5 | TF-IDF + LR | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Vocabulary overlap: 'transaction declined' and 'balance reduced' are payment_failure words. |
| 6 | TF-IDF + LR | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | Second complaint: 'delivery partner taking forever' is typical late_delivery wording and outweighed the missing item. |

Chosen for routing in Parts E and F: **Embeddings + MLP** (saved in `models/ticket_router.json`). It has the higher macro-F1 (0.9778 against 0.9500) and the better F1 on 6 of the 6 categories. It compares meaning rather than exact words, so it should cope better with new phrasings, at the cost of a one-time model download and slower answers. This choice is made on the test set, as the brief allows, so its score is slightly optimistic.

Check: `classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9853341579437256)`.
