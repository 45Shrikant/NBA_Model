# Labeling guide

Applies to generated data, to the review of `data/review/*.csv`, and to the hand-written gold sets
(`data/processed/gold_template_*.csv`). Label lists are defined once in `src/common.py`.

## 1. Intents (12)

| intent | use for | examples |
|---|---|---|
| GREETING | greeting only, no request | "hi", "good morning sir" |
| TRIP_PLANNING | general wish to plan a trip; motivation statements; rich openers that mix many slots | "planning a trip", "need a break from office stress", "family trip to Goa in Jan, 5 days, 40k" |
| DESTINATION_SEARCH | choosing / naming a destination or destination style | "where should we go in May", "we prefer a hill station", "Goa" (answer to destination ask) |
| PACKAGE_SEARCH | asking to see packages / options | "show me some packages", "yes show" |
| BUDGET_ENQUIRY | price, cost, budget questions **or statements** | "how much for 5 days", "our budget is around 40k" |
| DATE_ENQUIRY | dates, season, timing, duration questions **or statements** | "best time for Ladakh?", "we want to go in January for 5 days" |
| ACTIVITY_ENQUIRY | activities / things to do, questions or preferences | "we like beaches", "is scuba possible there" |
| ACCOMMODATION_ENQUIRY | hotels, rooms, stay type | "we prefer a homestay", "which hotel is it" |
| BOOKING_ENQUIRY | wanting to book, asking for a quote, payment, **accepting a shown package** | "book it pls", "send the quotation", "ok" (after a package) |
| PACKAGE_OBJECTION | rejecting / complaining about an offer (price, quality, fit) | "this is too expensive for us", "hotel looks basic" |
| INFORMATION_REQUEST | practical info: inclusions, visa, weather, policies, itinerary | "does it include flights", "is visa required" |
| HUMAN_ASSISTANCE | wants a person, call back, agent | "can I talk to a person", "pls call me" |

### The topic rule (messages that *provide* information)
There is no "provide info" class. A message that gives information is labelled by its **topic**:

- "Our budget is around 40k" -> BUDGET_ENQUIRY
- "We want to go in January" / "for 5 days" -> DATE_ENQUIRY
- "We like beaches" -> ACTIVITY_ENQUIRY (an activity/preference). "We want a beach destination" -> DESTINATION_SEARCH (a place type).
- "We prefer a 4 star hotel" -> ACCOMMODATION_ENQUIRY
- An answer to an agent question is labelled by the topic of that question, even if it carries extra slots: after ASK_BUDGET, "40k for 5 days in Goa" -> BUDGET_ENQUIRY.
- An opener or message that mixes 3+ topics with no dominant one -> TRIP_PLANNING (or PACKAGE_SEARCH / BOOKING_ENQUIRY if it explicitly asks for packages / a quote).
- Vague or deflecting replies keep the topic: "not sure about the budget yet", "what would be a reasonable budget?" -> BUDGET_ENQUIRY.

### Edge cases
- Irritated replies are labelled by what they ask for: "ugh just show me some packages" -> PACKAGE_SEARCH (NEGATIVE); "too many questions, connect me to someone" -> HUMAN_ASSISTANCE.
- Bare acknowledgements ("ok", "yes", "sure", "fine") are only generated as acceptance of a shown package -> BOOKING_ENQUIRY. In the gold set, label them by context; note that a single-message classifier cannot see context.
- Changing a requirement after a package ("can we do it in March instead") -> topic of the change (DATE_ENQUIRY / BUDGET_ENQUIRY).
- "{budget} is all we have, anything cheaper?" after a package -> PACKAGE_OBJECTION (the objection dominates).

## 2. Sentiment (3)
- **NEGATIVE**: objections, complaints, irritation, impatience ("why so many questions"), disappointment. Every PACKAGE_OBJECTION is NEGATIVE.
- **POSITIVE**: thanks, excitement, liking/acceptance ("perfect, let's book it", "we love scuba").
- **NEUTRAL**: plain questions and information, including polite requests ("kindly share packages").
Generated sentiment = template sentiment, then rules: objection or complaint words -> NEGATIVE; thanks/excitement words on a neutral template -> POSITIVE.

## 3. Entities (span slots)
`destination, budget, travel_dates, duration, preferred_activities, accommodation_preference`.
- Spans are character offsets with `text[start:end] == entity.text`; spans align with word tokens.
- Destination style phrases ("a hill station", "somewhere with beaches") are `destination` spans (value `STYLE:<X>`).
- Budget spans include approximators ("under 50k", "around 40 thousand", "50-60k").
- Date spans exclude the leading preposition ("in **January**", "during **Diwali**"); duration spans include the unit ("**5 days**", "**5D/4N**").
- Group phrases ("family of 4") and motivations are **not** spans; they are message-level labels `travel_type` and `travel_motivation` (NONE when not stated in that message).

## 4. Stages
Computed after merging the message into the session state:
1. OBJECTION_HANDLING: intent is PACKAGE_OBJECTION, or NEGATIVE sentiment right after RECOMMEND_PACKAGE / SHOW_ALTERNATIVE.
2. CONVERSION: BOOKING_ENQUIRY after a package was shown, or a quotation was already requested.
3. RECOMMENDATION: qualified (budget + dates + duration + destination-or-activities known) or a package was shown.
4. QUALIFICATION: 2+ core slots known (destination, budget, dates, duration, activities).
5. DISCOVERY: otherwise.

## 5. NBA playbook (priority order)
| # | condition | label | acceptable_actions |
|---|---|---|---|
| R1 | HUMAN_ASSISTANCE, or NEGATIVE on 2 consecutive customer turns, or 3rd objection | HUMAN_HANDOFF | HUMAN_HANDOFF |
| R2 | PACKAGE_OBJECTION and a package was shown | SHOW_ALTERNATIVE | + ASK_BUDGET if budget unknown |
| R3 | BOOKING_ENQUIRY / acceptance after a package | SEND_QUOTATION | SEND_QUOTATION |
| R4 | qualified and no package shown | RECOMMEND_PACKAGE | + one optional ask (bonding/activities/motivation) |
| R4b | package shown, follow-up question or requirement change | RECOMMEND_PACKAGE | + SHOW_ALTERNATIVE |
| R5 | first turn with no extractable info | OPEN_DISCOVERY | + EXPLORE_MOTIVATION, ASK_DESTINATION_STYLE (not for pure greetings) |
| R6 | otherwise: ask for a missing item | sampled by sales style | all valid asks |
| R7 | nothing left to ask | RECOMMEND_PACKAGE | RECOMMEND_PACKAGE |

Valid asks (R6): EXPLORE_MOTIVATION (motivation unknown, fewer than 3 core slots known), ASK_BUDGET, ASK_TRAVEL_DATES (dates or duration unknown), ASK_DESTINATION_STYLE (destination and activities unknown), EXPLORE_ACTIVITIES (activities unknown), EXPLORE_BONDING_ACTIVITIES (FAMILY/FRIENDS/COUPLE, activities unknown, 2+ of destination/budget/dates/duration known). An ask is never chosen if its slot is filled, and each ask is used at most twice (one re-ask after a deflection). Accommodation is optional: it is reported in `missing_information` but no action asks for it.

When hand-labelling gold NBA rows, choose the single best action and list every reasonable alternative in `acceptable_actions`.
