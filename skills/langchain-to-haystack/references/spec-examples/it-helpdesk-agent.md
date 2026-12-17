---
spec: "0.1"
type: agent
name: it-helpdesk-agent
summary: Answers employees' IT questions, fixes common account problems and opens a ticket for the rest.
tags: [it-support, chat, internal]
source: https://wiki.example.com/it/helpdesk-agent
---
# IT helpdesk agent

## Use case

Help employees with IT problems in the company chat. The agent answers from the IT handbook, fixes common account problems itself and hands everything else to the IT team.

## User scenarios

### Answer from the handbook

An employee asks how something works.

- **E1**
  - Input: "How do I set up the VPN on my phone?"
  - Expected: the agent answers with the steps from the handbook (T1) and names the page they come from.

### Unlock an account

An employee is locked out of an account.

- **E2**
  - Given: the account of the employee is locked after too many wrong passwords.
  - Input: "I can't log in any more."
  - Expected: the agent unlocks the account (T3) and tells the employee to try again.

### Hand over to the IT team

An employee has a problem the agent can't solve.

- **E3**
  - Input: "My laptop screen is broken." The message comes with a photo of the screen (T6).
  - Expected: the agent opens a ticket (T2) and replies with the ticket number.

### Research a question

An employee asks a question that the handbook doesn't cover.

- **E4**
  - Input: "Which password managers work on all our operating systems?"
  - Expected: the agent hands the question to the research agent (T4) and replies with a short version of its report.

## Requirements

- **R1** The agent must search the handbook (T1) before it answers a how-to question.
- **R2** The agent must name the handbook page that an answer comes from.
- **R3** When an account is locked, the agent must unlock it (T3) only for the employee who is writing.
- **R4** When the VPN doesn't work, the agent must follow the VPN playbook (T5).
- **R5** When a question needs research on the web, the agent must hand it to the research agent (T4).
- **R6** If the agent can't solve a problem, the agent must open a ticket (T2) and reply with the ticket number.
- **R7** If a tool fails, the agent must tell the employee and must not try again without saying so.
- **R8** The agent must not reset passwords, change permissions or delete anything.
- **R9** The agent must answer in the language of the employee.

## Inputs and outputs

- Input: one chat message per turn, with the conversation history. A message can come with uploaded files (T6).
- Output: a free-text answer. It contains the ticket number when a ticket was opened.

## Execution logic

1. **Find the employee**: Look up the account of the employee who is writing (T3), before anything else.
2. **Solve or hand over**: The model decides which tools it uses and in which order. This part is not fixed.
3. **Tell the IT team**: If a ticket was opened, post one line about it to the channel of the IT team (T7).

## Tools, data, and integrations

- **T1** Search the IT handbook.
  - Type: tool
  - Name: `search_handbook`
- **T2** Open a ticket for the IT team.
  - Type: tool
  - Name: `create_ticket`
  - Secret: `TICKET_SYSTEM_TOKEN`
- **T3** Look up and unlock accounts in the identity system.
  - Type: mcp-server
  - Name: `identity`
  - Location: `https://identity.example.com/mcp`
  - Secret: `IDENTITY_MCP_TOKEN`
- **T4** Hand a question that needs research on the web over to the research agent.
  - Type: agent
  - Location: `deep-research-agent.md`
- **T5** The playbook for VPN problems.
  - Type: skill
  - Location: `skills/vpn-troubleshooting/`
- **T6** Files that employees upload in the chat, such as a screenshot of an error.
  - Type: data-source
- **T7** The chat channel of the IT team, where a line about every opened ticket is posted.
  - Type: system
  - Location: `#it-support`

## Technical decisions

- **D1** Chat model: Claude Sonnet 5.5 on Bedrock. Why: only models on Bedrock are approved for employee data.
- **D2** Model calls per run: at most 15.
- **D3** Handbook passages per search: 5.

## Open questions

- **Q1** Should the agent see earlier conversations of the same employee? Default: no, only the current conversation.
