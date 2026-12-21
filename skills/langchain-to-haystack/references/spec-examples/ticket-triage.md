---
spec: "0.1"
type: workflow
name: ticket-triage
summary: Sorts a support ticket, drafts a reply for its category and has the draft reviewed before it is returned.
tags: [support, triage]
---
# Ticket triage

## Use case

Draft a first reply to a support ticket of an online invoicing product. Support staff run it on a new ticket and get the category, the urgency and a reply they can send.

## User scenarios

### A billing ticket

A customer writes about a wrong charge.

- **E1**
  - Input: "I was charged twice for my subscription this month."
  - Expected: the workflow returns the category billing and a reply of at most 120 words that apologises once and is signed "Ledgerly Billing Support".

### A draft that the review rejects

The first draft promises something that the ticket doesn't support.

- **E2**
  - Given: the review rejects the first draft, because it promises a refund within two days.
  - Input: "I want my money back for last month."
  - Expected: the workflow writes a second draft with the feedback of the review and returns that one.

### A ticket that fits no category

A customer asks something that is neither about billing nor about a technical problem.

- **E3**
  - Input: "Do you have an office in Lisbon?"
  - Expected: the workflow returns the category other and the fixed text, without a draft by a model.

## Requirements

- **R1** The workflow must sort a ticket about charges, refunds, plan changes or the customer's own subscription into the category billing.
- **R2** The workflow must sort a ticket about errors, login problems or anything that does not work as documented into the category technical.
- **R3** The workflow must sort every other ticket into the category other.
- **R4** When a ticket is about both billing and a technical problem, the workflow must sort it into the category other.
- **R5** If the customer can't work or has lost money, the workflow must set the urgency to high.
- **R6** The workflow must set the urgency of every other ticket to low.
- **R7** When a billing ticket is about a wrong charge, the workflow must apologise once, in the first sentence of the reply.
- **R8** The workflow must not promise a refund that is faster than 5 to 7 business days.
- **R9** The workflow must not promise a specific amount for a refund.
- **R10** When the urgency is high, the workflow must say in the reply that the ticket is handled with priority.
- **R11** The workflow must keep a billing reply to at most 120 words.
- **R12** The workflow must sign a billing reply as "Ledgerly Billing Support".
- **R13** The workflow must give at most three numbered steps in a technical reply.
- **R14** If a technical ticket doesn't name the browser and the time of the error, the workflow must ask for them.
- **R15** The workflow must keep a technical reply to at most 150 words.
- **R16** The workflow must sign a technical reply as "Ledgerly Technical Support".
- **R17** The workflow must not promise a date for a fix.
- **R18** When the category is other, the workflow must return a fixed text that says a member of the support team will reply within one business day, without a model call and without a review.
- **R19** The workflow must have every draft reviewed before it returns it.
- **R20** The workflow must accept a draft only if it answers what the ticket asks and is polite.
- **R21** The workflow must reject a draft that promises a date, an amount or a feature that the ticket doesn't support.
- **R22** The workflow must reject a draft that contains a placeholder such as "[name]".
- **R23** When the review rejects a draft, the workflow must write the reply again, with the rejected draft and the feedback of the review in the request.
- **R24** The workflow must write at most as many drafts per ticket as the limit allows (D2).
- **R25** When the limit on drafts (D2) is reached, the workflow must return the last draft even if the review rejected it.
- **R26** The workflow must keep a log with one entry for every step it ran, in the order of the steps.
- **R27** If a model call fails, or its answer doesn't fit the format that the step needs, the workflow must stop with an error and must not return a reply.
- **R28** The workflow must only return the reply and must not send anything to the customer itself.

## Inputs and outputs

- Input: the text of one ticket.
- Output: the category, the urgency and the reply. The log, the number of drafts and the last verdict of the review come back together with them.

## Execution logic

1. **Classify**: Find the category and the urgency of the ticket with the chat model (D1).
2. **Escalate**: Runs only when the category is other. Return the fixed text and stop.
3. **Draft**: Runs for the categories billing and technical. Write a reply for the category with the chat model (D1). Takes the ticket, and the urgency of step 1. From the second round on it also takes the rejected draft and the feedback of step 4.
4. **Review**: Judge the draft against the ticket with the chat model (D1). If the review rejects the draft and the limit on drafts (D2) is not reached, go back to step 3. Otherwise return the draft.

## Technical decisions

- **D1** Chat model: GPT-5.4 mini.
- **D2** Drafts per ticket: at most 2.
