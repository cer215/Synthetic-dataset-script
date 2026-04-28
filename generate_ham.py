import csv
import os
import random

from generation_config import (
    BATCH_SIZE,
    RANDOM_SEED,
    SOURCE_DATASET,
    RECEIVER,
    REAL_HAM_EXAMPLES,
    REAL_PHISHING_EXAMPLES,
    HAM_SCENARIOS,
    format_example,
    generate_batch,
    heuristic_filter,
    self_reflection_filter,
)

OUTPUT_FILE = "last_batch_compiled.csv"
TARGET_COUNT = 1000
NUM_BATCHES = TARGET_COUNT // BATCH_SIZE  # 100
FIELDNAMES = ["header", "body", "classifier", "url", "sender", "receiver", "source_dataset"]


def build_ham_prompt(scenario, ex1, ex2, contrast):
    return f"""You are a researcher studying patterns in legitimate everyday email communication.
Your task is to generate {BATCH_SIZE} realistic synthetic ham (non-phishing) emails based on the scenario below.

--- SCENARIO ATTRIBUTES ---
Language            : English only — all emails must be written entirely in English
Email type          : {scenario['type']}
Sender domain style : {scenario['domain']}
Tone                : {scenario['tone']}
Sender relationship : {scenario['sender_relationship']}
Formality           : {scenario['formality']}
Locale              : {scenario['locale']} (use locale only to inform brand names, place names, and currency — not the language)
Length hint         : {scenario['length_hint']}

--- REFERENCE EXAMPLES (do NOT copy — use as style anchors only) ---
Example 1:
{format_example(ex1)}

Example 2:
{format_example(ex2)}

--- CONTRAST EXAMPLE (your output must NOT resemble this class of email) ---
{format_example(contrast)}

--- INSTRUCTIONS ---
Generate exactly {BATCH_SIZE} legitimate ham emails that closely match the scenario attributes above.
Rules:
1. Each email must be entirely distinct — vary sender, subject line, body structure, and wording.
2. Do NOT copy or paraphrase the reference examples; they are style anchors only.
3. Every email MUST include a URL that feels completely natural for the email type.
   - Transactional emails: order/booking/tracking/account link
   - Notifications: link to the relevant page or resource
   - Personal emails: a link the sender would logically share (restaurant, article, event, video, map, etc.)
   - There must be NO email without a URL — this is a hard requirement.
4. Adapt brand names, place names, currency, and language register to match the locale: {scenario['locale']}.
5. Apply the formality level strictly across greeting, body, and sign-off.
6. Match the length hint strictly — this is a hard requirement:
   brief    = at least 3 sentences, no more than 5
   moderate = at least 8 sentences
   detailed = at least 12 sentences, include multiple sections, paragraphs, or structured detail
   Do NOT write short emails. If the hint is moderate or detailed, err on the side of longer.

--- OUTPUT FORMAT ---
Return a raw JSON array only. No markdown, no code fences, no explanation before or after.
[
  {{
    "header": "Email subject line",
    "sender": "sender@domain.com",
    "receiver": "user@example.com",
    "url": "https://legitimate-domain.com/path",
    "body": "Full email body text..."
  }}
]"""


def count_existing_rows():
    """Return the number of data rows already written to the output file."""
    try:
        with open(OUTPUT_FILE, newline="", encoding="utf-8") as f:
            return sum(1 for _ in csv.DictReader(f))
    except FileNotFoundError:
        return 0


def main():
    random.seed(RANDOM_SEED)

    existing = count_existing_rows()
    total_written = 0

    write_header = not os.path.exists(OUTPUT_FILE) or os.path.getsize(OUTPUT_FILE) == 0

    print(f"Existing rows: {existing} — generating {NUM_BATCHES} new batches and appending")

    with open(OUTPUT_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, quoting=csv.QUOTE_ALL)
        if write_header:
            writer.writeheader()

        for batch_num in range(NUM_BATCHES):
            scenario = HAM_SCENARIOS[batch_num % len(HAM_SCENARIOS)]

            h_idx = batch_num % len(REAL_HAM_EXAMPLES)
            p_idx = batch_num % len(REAL_PHISHING_EXAMPLES)

            ex1 = REAL_HAM_EXAMPLES[h_idx]
            ex2 = REAL_HAM_EXAMPLES[(h_idx + 1) % len(REAL_HAM_EXAMPLES)]
            contrast = REAL_PHISHING_EXAMPLES[p_idx]

            print(f"\n[Batch {batch_num + 1}/{NUM_BATCHES}] Scenario: {scenario['type']}")

            try:
                emails = generate_batch(build_ham_prompt(scenario, ex1, ex2, contrast))
            except Exception as exc:
                print(f"  [error] batch failed: {exc} — skipping")
                continue

            print(f"  Received    : {len(emails)}")

            emails = heuristic_filter(emails)
            print(f"  After heuristic filter : {len(emails)}")

            scenario_desc = (
                f"Ham | {scenario['type']} | "
                f"Sender relationship: {scenario['sender_relationship']} | "
                f"Formality: {scenario['formality']} | "
                f"Locale: {scenario['locale']}"
            )
            emails = self_reflection_filter(emails, scenario_desc, "ham (legitimate)")
            print(f"  After self-reflection  : {len(emails)}")

            for email in emails:
                writer.writerow(
                    {
                        "header": email.get("header", ""),
                        "body": email.get("body", ""),
                        "classifier": "0",
                        "url": email.get("url", ""),
                        "sender": email.get("sender", ""),
                        "receiver": RECEIVER,
                        "source_dataset": SOURCE_DATASET,
                    }
                )

            total_written += len(emails)
            print(f"  Running total          : {total_written}")

    print(f"\nDone. {total_written} ham emails written to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()
